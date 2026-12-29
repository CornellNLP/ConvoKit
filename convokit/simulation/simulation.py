"""Run an AI agent simulation and return it as a ConvoKit Corpus."""

from pathlib import Path
from typing import Iterable, Optional

from convokit.model import Corpus
from convokit.model import Conversation
from .continue_conversation import continue_conversation
from .create_simulation import FirebaseBackend, create_simulation, load_simulation_config
from .traust_sim import DEFAULT_TRAUST_IMAGE, run_traust_sim
from .traust_to_corpus import traust_to_corpus


def simulate(
    gemini_api_key: str | None = None,
    sim_yaml: str | Path | dict | None = None,
    *,
    conversation: Conversation | None = None,
    num_utterances: int = 5,
    runs: int = 1,
    experiments: Optional[Iterable[str | int]] = None,
    seed: int = 0,
    time_limit: bool = True,
    fake: bool = False,
    image: str = DEFAULT_TRAUST_IMAGE,
    runtime: str | None = None,
    out_dir: str | Path | None = None,
    project_id: str | None = None,
    dl_api_key: str | None = None,
    backend: FirebaseBackend | None = None,
    wait_timeout: float | None = None,
    max_concurrent: int = 4,
    start_interval: float = 5.0,
) -> Corpus:
    """Run a simulation and return its conversations as a ConvoKit Corpus, or continue an
    existing conversation.

    Pass either ``sim_yaml``, to run the conversations it describes, or ``conversation``, to
    generate ``num_utterances`` more messages for an existing ConvoKit conversation (from any
    corpus). For a conversation, a simulation YAML is built from its transcript and metadata
    (see :mod:`convokit.simulation.continue_conversation`).

    By default the simulation runs locally with `traust-sim
    <https://github.com/CornellNLP/traust-sim>`_: its container image (``image``) is run once with
    Docker, Podman or udocker (see :func:`convokit.simulation.traust_sim.run_traust_sim`), it
    simulates every conversation in memory, calling Gemini directly, and exits. No ConvoArena
    backend is needed. To run a ``sim_yaml`` on your own ConvoArena deployment instead, pass its
    Firebase ``project_id`` and a ``dl_api_key``, or a prebuilt ``backend``. Continuing a
    conversation only runs locally.

    Examples::

        from convokit import Corpus, download
        from convokit.simulation import simulate

        # run a simulation YAML locally (the key can also come from GEMINI_API_KEY)
        corpus = simulate(gemini_api_key="...", sim_yaml="simulation.yaml")
        corpus.print_summary_stats()

        # check the YAML and your container setup with a scripted model (no Gemini calls)
        corpus = simulate(sim_yaml="simulation.yaml", fake=True)

        # continue an existing conversation with 5 new messages
        convo = Corpus(filename=download("habermas-machine-corpus")).random_conversation()
        continued = simulate(gemini_api_key="...", conversation=convo, num_utterances=5)

        # run on your own ConvoArena deployment (Gemini key saved in its web UI)
        corpus = simulate(sim_yaml="simulation.yaml", project_id="my-convoarena",
                          dl_api_key="dlb_live_...")

    :param gemini_api_key: Gemini API key the agents use. Defaults to the ``GEMINI_API_KEY``
        environment variable for local runs; not needed with ``fake=True``. Must not be passed
        with a deployed backend, which uses the Gemini key saved in its web UI (Settings) by
        the account that owns the ConvoArena API key.
    :param sim_yaml: the simulation YAML, as a file path, the YAML text, or the
        parsed dict (see :mod:`convokit.simulation.create_simulation` for the format).
    :param conversation: a ConvoKit Conversation to continue instead of running ``sim_yaml``
        (see :func:`convokit.simulation.continue_conversation.continue_conversation`). Local
        only.
    :param num_utterances: with ``conversation``: how many new messages to generate (mediator
        messages count)
    :param runs: local runs only: how many times to run each pairing and block combination, or,
        with ``conversation``, how many independent continuations to generate (run ``i`` uses
        seed ``seed + i``)
    :param experiments: local ``sim_yaml`` runs only: the pairings to run, by pairing ID or
        1-based number. Defaults to every pairing that can be simulated (pairings with a human
        seat or fewer than two agents are skipped with a warning).
    :param seed: local runs only: base random seed (agent names, block draws, turn order)
    :param time_limit: local runs only: whether to stop each conversation after the YAML's
        ``max_time`` minutes (with ``conversation``: after 10 minutes)
    :param fake: local runs only: use traust-sim's scripted fake model instead of Gemini, with
        no API calls (to check a YAML or your container setup)
    :param image: local runs only: the traust-sim image to run
    :param runtime: local runs only: ``"docker"``, ``"podman"`` or ``"udocker"``; by default the
        first that works
    :param out_dir: local runs only: directory to also keep traust-sim's raw run files in
        (``<out_dir>/<conversation id>.json``; a file from an earlier call with the same name is
        replaced, see :func:`convokit.simulation.traust_sim.run_traust_sim`)
    :param project_id: Firebase project ID of a deployed ConvoArena to run
        on instead of locally. Requires ``dl_api_key``; cannot be
        combined with ``backend``.
    :param dl_api_key: ConvoArena API key, created in the deployment's web
        UI under Settings -> API Keys. Used only with ``project_id``.
    :param backend: a :class:`convokit.simulation.create_simulation.FirebaseBackend` to run on, as
        an alternative to ``project_id`` and ``dl_api_key``.
    :param wait_timeout: seconds to wait for the conversations to finish before keeping the
        ones that did. On a deployment, defaults to the YAML's ``max_time`` plus 5 minutes;
        locally, there is no limit beyond ``max_time``.
    :param max_concurrent: how many conversations run (locally) or are set up (on a deployment)
        at the same time. Lower it if Gemini rate limits cause model calls to fail.
    :param start_interval: deployment only: minimum seconds between the starts of two
        conversations' setup.
    :return: with ``sim_yaml``, a Corpus with one Conversation per pairing, block combination
        and run, with IDs like ``<pairing id>-b<n>-r<i>`` (see
        :func:`convokit.simulation.traust_to_corpus.traust_to_corpus`). With ``conversation``,
        a Corpus with one Conversation per run (``<conversation id>-cont<run>``): the original
        utterances (``meta["simulated"] == False``) followed by the generated ones
        (``meta["simulated"] == True``). Either way, ``corpus.ai_meta["simulation_config"]``
        holds the simulation YAML that was run.
    :raises ValueError: if neither or both of ``sim_yaml`` and ``conversation`` are given,
        ``sim_yaml`` is invalid, or the arguments are inconsistent: both ``project_id`` and
        ``backend``, ``project_id`` without ``dl_api_key``, ``gemini_api_key`` with a deployed
        backend, ``conversation`` with a deployed backend, or no Gemini key for a local run
        (unless ``fake``).
    :raises convokit.simulation.traust_sim.TraustSimError: if the container cannot be run or no
        conversation finished
    """
    if (sim_yaml is None) == (conversation is None):
        raise ValueError("pass either sim_yaml or conversation")
    if conversation is not None:
        if project_id is not None or backend is not None:
            raise ValueError("continuing a conversation only runs locally (with traust-sim)")
        return continue_conversation(
            conversation,
            gemini_api_key,
            num_utterances,
            runs=runs,
            seed=seed,
            max_time=10 if time_limit else 24 * 60,
            fake=fake,
            image=image,
            runtime=runtime,
            max_concurrent=max_concurrent,
            out_dir=out_dir,
            wait_timeout=wait_timeout,
        )

    config = load_simulation_config(sim_yaml)

    if project_id is not None:
        if backend is not None:
            raise ValueError("pass either project_id or backend, not both")
        if not dl_api_key:
            raise ValueError(
                "dl_api_key is required with project_id; create one in the "
                "deployment's web UI under Settings -> API Keys"
            )
        backend = FirebaseBackend(project_id=project_id, api_key=dl_api_key)

    if backend is not None:
        if gemini_api_key:
            raise ValueError(
                "gemini_api_key is only used for local runs; on your own "
                "deployment, save the Gemini key in the web UI's Settings instead"
            )
        return create_simulation(backend, config, wait_timeout, max_concurrent, start_interval)

    results = run_traust_sim(
        config,
        gemini_api_key,
        runs=runs,
        experiments=experiments,
        seed=seed,
        time_limit=time_limit,
        max_concurrent=max_concurrent,
        fake=fake,
        image=image,
        runtime=runtime,
        out_dir=out_dir,
        wait_timeout=wait_timeout,
    )
    corpus = traust_to_corpus(results)
    corpus.ai_meta = {"simulation_config": config}
    return corpus
