"""Run a simulation YAML with traust-sim in its published container image.

traust-sim (https://github.com/CornellNLP/traust-sim) simulates the conversations of a
Simulation Toolkit ``simulation.yaml`` in memory, with no ConvoArena backend: each conversation
runs as a Python process making model calls directly. Its image is a one-shot job, so this module
writes the YAML to a work directory, mounts it into the container, runs every conversation, and
reads back one JSON file per conversation (``traustsim.Simulation.to_dict``), which
:func:`convokit.simulation.traust_to_corpus.traust_to_corpus` turns into a ConvoKit Corpus.

As with :class:`convokit.simulation.dl_container.BackendContainer`, Docker is used when a Docker
daemon is available, then Podman, then (on Linux only, e.g. Google Colab) udocker.
"""

from __future__ import annotations

import itertools
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import uuid
from collections import deque
from pathlib import Path
from typing import Iterable, Optional

from .dl_container import _default_runtime, _download_udocker, _is_root, _run, _udocker_command

__all__ = ["run_traust_sim", "TraustSimError", "DEFAULT_TRAUST_IMAGE", "block_variants"]

# Pin a version tag rather than :latest so notebooks keep working when the image changes.
DEFAULT_TRAUST_IMAGE = "ghcr.io/cornellnlp/traust-sim:v0.1.0"

_WORKDIR = "/work"  # where the work directory is mounted in the container
_OUT = "runs"  # subdirectory of the work directory the runs are saved to

# Runs inside the container (Python 3.12 with traust-sim installed). It runs every job at once,
# at most max_concurrent at a time, and saves each conversation as soon as it ends, so the ones
# that finished are kept if the container is stopped early.
_RUNNER = r"""
import asyncio, json, sys, time, traceback, warnings
from pathlib import Path
from traustsim.models.base import ModelRequest, Status
from traustsim.toolkit import SimulationFile, fake_backend, run_with_time_limit

opts = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
out = Path(opts["out_dir"])
out.mkdir(parents=True, exist_ok=True)
backend = fake_backend() if opts["fake"] else None
# continuing an existing conversation: {"names": [...], "history": [...], "max_new": n}
cont = opts.get("continuation")


def say(text):
    print(text, flush=True)


def with_history(sim):
    # The seats get the conversation's speaker names (in pairing order) instead of animal
    # names, and the conversation so far is posted as it was, so the run continues it.
    names = cont["names"]
    agents = dict(zip(names, (sim.metadata.get("agents") or {}).values()))
    sim = sim.copy(participants=[p.model_copy(update={"name": n}) for p, n in zip(sim.participants, names)],
                   max_utterances=len(cont["history"]) + cont["max_new"],
                   metadata={**sim.metadata, "agents": agents})
    for message in cont["history"]:
        sim.add(message["speaker"], message["text"])
    sim.opened = bool(cont["history"])   # no opening round: the conversation is under way
    return sim


async def run_limited(sim, minutes):
    if not cont:
        return await run_with_time_limit(sim, minutes)
    deadline = time.monotonic() + minutes * 60 if minutes else None
    await sim.run(max_new=cont["max_new"],
                  until=(lambda _: time.monotonic() >= deadline) if deadline else None)
    if sim.stop_reason == "until":
        sim.stop_reason = "time limit"


jobs = []
for variant, data in enumerate(opts["variants"]):
    file = SimulationFile(data, opts["name"])
    if opts["experiments"] is None:
        chosen = file.simulatable()
        for e in file.experiments:
            if e not in chosen and variant == 0:
                say(f"WARNING: skipping pairing {e.id} ({e.label}): {e.problem()}")
    else:
        chosen = [file.experiment(e) for e in opts["experiments"]]
    for exp in chosen:
        base = file.build(exp, backend, opts["seed"])
        for i in range(opts["runs"]):
            sim = base.copy(seed=opts["seed"] + i)
            if cont:
                sim = with_history(sim)
            sim.metadata.update(run=i + 1, variant=variant,
                                conversation_id=f"{exp.id}-b{variant + 1}-r{i + 1}")
            jobs.append((file, sim))

if not jobs:
    say("ERROR: the simulation has no pairing that can be simulated")
    sys.exit(2)


async def preflight():
    # One tiny call per model before starting. traust-sim records a failed call only as an
    # "error" turn, without the provider's message, so a bad key or an unavailable model would
    # otherwise show up as conversations that stall with no messages.
    backends = {}
    for _, sim in jobs:
        for p in sim.participants:
            for b in (p.backend, getattr(p.assistant, "backend", None)):
                if b is not None:
                    backends.setdefault(str(b.config()), b)
        if sim.assistant is not None and getattr(sim.assistant, "backend", None) is not None:
            backends.setdefault(str(sim.assistant.backend.config()), sim.assistant.backend)
    failed = []
    for b in backends.values():
        result = await b.generate(ModelRequest("Reply with the word OK.", num_retries=1, purpose="preflight"))
        if result.status != Status.OK:
            failed.append(f"{b.config()}: {result.raw.get('error') or result.raw}")
    return failed


if not opts["fake"]:
    problems = asyncio.run(preflight())
    if problems:
        say("ERROR: model calls fail, so no conversation could run:")
        for problem in problems:
            say(f"  {problem}")
        sys.exit(3)
say(f"running {len(jobs)} conversation(s), up to {opts['max_concurrent']} at a time...")
limit = asyncio.Semaphore(max(1, opts["max_concurrent"]))
done = 0


async def run(file, sim):
    global done
    cid = sim.metadata["conversation_id"]
    async with limit:
        try:
            await run_limited(sim, file.max_time if opts["time_limit"] else None)
        except Exception:
            say(f"WARNING: conversation {cid} failed:\n{traceback.format_exc()}")
            sim.stop_reason = "error"
        sim.save(out / f"{cid}.json")
        done += 1
        say(f"[{done}/{len(jobs)}] {cid}: {sim.stop_reason}, {len(sim.messages)} messages")


async def main():
    await asyncio.gather(*(run(f, s) for f, s in jobs))


with warnings.catch_warnings():
    warnings.simplefilter("always")
    warnings.showwarning = lambda message, *_, **__: say(f"warning: {message}")
    asyncio.run(main())
"""


class TraustSimError(RuntimeError):
    """Raised when traust-sim cannot be run, or produces no conversations."""


def block_variants(config: dict) -> list[list[dict]]:
    """Return every combination of the YAML's block descriptions, each as a list of
    ``{"name", "description"}`` (one list with no blocks if the YAML has none)."""
    options = [
        [
            {"name": block.get("name", ""), "description": description}
            for description in (block.get("descriptions") or [block.get("description", "")])
        ]
        for block in config.get("blocks") or []
        if isinstance(block, dict)
    ]
    return [list(combo) for combo in itertools.product(*options)]


def _variant_configs(config: dict) -> list[dict]:
    """One copy of the config per block combination, each block narrowed to one description,
    so that traust-sim (which draws one description per block) runs every combination."""
    return [
        {
            **config,
            "blocks": [{"name": b["name"], "descriptions": [b["description"]]} for b in combo],
        }
        for combo in block_variants(config)
    ]


def run_traust_sim(
    config: dict,
    gemini_api_key: str | None = None,
    *,
    runs: int = 1,
    experiments: Optional[Iterable[str | int]] = None,
    seed: int = 0,
    time_limit: bool = True,
    max_concurrent: int = 4,
    fake: bool = False,
    image: str = DEFAULT_TRAUST_IMAGE,
    runtime: Optional[str] = None,
    pull: bool = False,
    out_dir: str | os.PathLike[str] | None = None,
    wait_timeout: float | None = None,
) -> list[dict]:
    """Run every pairing of a simulation config with traust-sim and return the saved runs.

    Each pairing runs once per combination of block descriptions, ``runs`` times each (run ``i``
    has seed ``seed + i``). Progress is printed as conversations finish.

    Example::

        from convokit.simulation import load_simulation_config, run_traust_sim, traust_to_corpus

        config = load_simulation_config("simulation.yaml")
        runs = run_traust_sim(config, gemini_api_key="...")
        corpus = traust_to_corpus(runs)

    :param config: the parsed simulation YAML (see
        :func:`convokit.simulation.create_simulation.load_simulation_config`)
    :param gemini_api_key: Gemini API key for the agents' model calls. Defaults to the
        ``GEMINI_API_KEY`` environment variable; not needed with ``fake=True``.
    :param runs: how many times to run each pairing and block combination
    :param experiments: the pairings to run, by pairing ID or 1-based number. Defaults to every
        pairing that can be simulated (pairings with a human seat or fewer than two agents are
        skipped with a warning).
    :param seed: base random seed (agent names, block draws, turn order)
    :param time_limit: whether to stop each conversation after the YAML's ``max_time`` minutes
    :param max_concurrent: how many conversations run at the same time. Lower it if Gemini
        rate limits cause model calls to fail.
    :param fake: use traust-sim's scripted fake model instead of Gemini (no API calls), e.g. to
        check a YAML or this setup
    :param image: the traust-sim image to run. Defaults to ``DEFAULT_TRAUST_IMAGE``.
    :param runtime: ``"docker"``, ``"podman"`` or ``"udocker"``; by default the first that works
    :param pull: whether to pull the image before running it, even if it is present locally
        (with Docker and Podman, a missing image is pulled either way)
    :param out_dir: directory to also keep traust-sim's run files in, as
        ``<out_dir>/<conversation id>.json`` (the conversation ID is ``<pairing id>-b<n>-r<i>``;
        loadable with ``traustsim.Simulation.load`` or
        :func:`convokit.simulation.traust_to_corpus.traust_to_corpus`). The container runs in a
        temporary directory either way, and the files are copied here when it stops, also if it
        was interrupted or timed out. A file from an earlier call with the same name is
        replaced; other files in ``out_dir`` are left alone and are not part of the results.
        By default the run files are not kept.
    :param wait_timeout: seconds after which the container is stopped; conversations that
        finished by then are kept. By default there is no limit beyond ``max_time``.
    :return: one dict per conversation, as saved by ``traustsim.Simulation.to_dict``
    :raises ValueError: if no Gemini API key is given or set and ``fake`` is False
    :raises TraustSimError: if the container runtime is missing or fails, or no conversation
        finished
    """
    gemini_api_key = gemini_api_key or os.environ.get("GEMINI_API_KEY")
    if not gemini_api_key and not fake:
        raise ValueError(
            "gemini_api_key is required (or set GEMINI_API_KEY), unless fake=True is used"
        )
    runtime = runtime or _default_runtime()
    if runtime not in ("docker", "podman", "udocker"):
        raise TraustSimError(f"Unknown runtime: {runtime!r}")
    if runtime == "udocker" and not sys.platform.startswith("linux"):
        raise TraustSimError(
            "udocker only works on Linux. Install and start Docker Desktop or Podman, and try again."
        )

    opts = {
        "name": str(config.get("name") or "simulation"),
        "variants": _variant_configs(config),
        "experiments": None if experiments is None else [str(e) for e in experiments],
        "runs": runs,
        "seed": seed,
        "time_limit": time_limit,
        "max_concurrent": max_concurrent,
        "fake": fake,
        "out_dir": f"{_WORKDIR}/{_OUT}",
        # set by convokit.simulation.continue_conversation: continue an existing conversation
        "continuation": config.get("continuation"),
    }

    # The container always runs in a fresh work directory, never in out_dir: it only ever sees
    # this run's files (not whatever else is in out_dir), and runs left in out_dir by an earlier
    # call can't end up in this call's results. Docker Desktop and Podman machines share the home
    # directory with their VM, but not always the system temp directory, so create it under the
    # home directory's cache.
    cache = Path.home() / ".cache" / "convokit-traust-sim"
    cache.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=cache))
    try:
        (work / "convokit_runner.py").write_text(_RUNNER, encoding="utf-8")
        (work / "convokit_options.json").write_text(json.dumps(opts), encoding="utf-8")
        output = _run_container(runtime, image, work, gemini_api_key, pull, wait_timeout)
        files = sorted((work / _OUT).glob("*.json"))
        results = [json.loads(f.read_text(encoding="utf-8")) for f in files]
        if not results:
            raise TraustSimError("traust-sim produced no conversations. Its output:\n" + output)
        return results
    finally:
        # also when the run is interrupted or fails, so the conversations that finished are kept
        if out_dir is not None:
            _keep_runs(work / _OUT, Path(out_dir))
        shutil.rmtree(work, ignore_errors=True)


def _keep_runs(runs_dir: Path, out_dir: Path) -> None:
    """Copy the run files of ``runs_dir`` into ``out_dir``, replacing files with the same name."""
    files = sorted(runs_dir.glob("*.json")) if runs_dir.is_dir() else []
    if not files:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy2(f, out_dir / f.name)
    print(f"kept {len(files)} run file(s) in {out_dir.resolve()}")


def _run_container(
    runtime: str,
    image: str,
    work: Path,
    gemini_api_key: str | None,
    pull: bool,
    wait_timeout: float | None,
) -> str:
    """Run the runner script in the image; print its output as it comes and return its tail."""
    env = dict(os.environ)
    script = [f"{_WORKDIR}/convokit_runner.py", f"{_WORKDIR}/convokit_options.json"]
    name = f"convokit-traust-sim-{uuid.uuid4().hex[:8]}"

    if runtime in ("docker", "podman"):
        _check_linux_containers(runtime)
        if pull:
            _run([runtime, "pull", image])
        # On Windows, Docker Desktop and Podman both accept a "C:\...:/work" volume
        cmd = [runtime, "run", "--rm", "--name", name, "-v", f"{work}:{_WORKDIR}"]
        cmd += ["--entrypoint", "python", "-e", "PYTHONUNBUFFERED=1"]
        if gemini_api_key:
            # passed through the environment, so the key isn't on the command line
            env["GEMINI_API_KEY"] = gemini_api_key
            cmd += ["-e", "GEMINI_API_KEY"]
        if runtime == "docker" and hasattr(os, "getuid") and sys.platform.startswith("linux"):
            # write the runs as the current user, so they can be read and deleted
            cmd += ["--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp"]
        cmd += [image, *script]
    else:
        udocker = _udocker_command() or _download_udocker()
        # Colab runs everything as root, which udocker refuses by default.
        base = udocker + (["--allow-root"] if _is_root() else [])
        _run(base + ["install"])  # one-time download of udocker's engines
        _run(base + ["pull", image])
        cmd = base + ["run", "--rm", f"--volume={work}:{_WORKDIR}", "--entrypoint=python"]
        cmd += ["--env=PYTHONUNBUFFERED=1"]
        if gemini_api_key:
            # udocker can't pass a variable through by name, and --env=NAME=VALUE would put the
            # key on the command line, where other users of the machine can see it (e.g. with
            # ps). So pass it in a file only this user can read, in the private work directory,
            # which is deleted after the run.
            env_file = work / "convokit_secrets.env"
            fd = os.open(env_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(f"GEMINI_API_KEY={gemini_api_key}")
            cmd += [f"--env-file={env_file}"]
        cmd += [image, *script]

    proc = subprocess.Popen(
        cmd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        # the container prints UTF-8 (agent avatars, model text); without this, Windows would
        # decode it with its ANSI code page and fail on the first character outside it
        encoding="utf-8",
        errors="replace",
        # POSIX only (ignored on Windows), so stop() can signal the whole process group
        start_new_session=True,
    )
    timed_out = threading.Event()

    def stop() -> None:
        if proc.poll() is not None:
            return
        if runtime in ("docker", "podman"):
            subprocess.run([runtime, "kill", name], capture_output=True, check=False)
        if hasattr(os, "killpg"):
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                return
            except (ProcessLookupError, OSError):
                pass
        proc.terminate()  # Windows has no process groups to signal

    def on_timeout() -> None:
        timed_out.set()
        stop()

    timer = threading.Timer(wait_timeout, on_timeout) if wait_timeout else None
    tail: deque[str] = deque(maxlen=50)
    try:
        if timer is not None:
            timer.start()
        assert proc.stdout is not None
        for line in proc.stdout:
            _print_safely(line)
            tail.append(line)
        proc.wait()
    except BaseException:  # e.g. KeyboardInterrupt: don't leave the container running
        stop()
        raise
    finally:
        if timer is not None:
            timer.cancel()

    output = "".join(tail)
    if timed_out.is_set():
        print(
            f"WARNING: stopped traust-sim after {wait_timeout:.0f}s; keeping finished conversations"
        )
    elif proc.returncode != 0:
        print(f"WARNING: traust-sim exited with code {proc.returncode}")
    return output


def _print_safely(text: str) -> None:
    """Print container output, replacing characters the console can't encode (e.g. emoji on a
    Windows console or redirected stdout using a legacy code page)."""
    try:
        print(text, end="", flush=True)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "ascii"
        print(text.encode(encoding, "replace").decode(encoding), end="", flush=True)


def _check_linux_containers(runtime: str) -> None:
    """Raise a clear error if Docker runs Windows containers, which can't run this Linux image
    (Docker Desktop on Windows can be switched between Linux and Windows containers)."""
    if runtime != "docker" or not sys.platform.startswith("win"):
        return
    result = subprocess.run(
        ["docker", "info", "--format", "{{.OSType}}"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode == 0 and result.stdout.strip().lower() == "windows":
        raise TraustSimError(
            "Docker Desktop is set to Windows containers, but traust-sim is a Linux image. "
            'Right-click the Docker icon in the taskbar and choose "Switch to Linux containers...", '
            "then try again."
        )
