"""Convert traust-sim runs into a ConvoKit Corpus.

A run is the JSON that traust-sim saves for one simulated conversation: one of the dicts
:func:`convokit.simulation.traust_sim.run_traust_sim` returns, one of the
``<out_dir>/<conversation id>.json`` files it keeps when given ``out_dir``, or a file saved
with ``traustsim.Simulation.save``. The conversion works as follows:

- Each run becomes a Conversation.
- Participant and public assistant (mediator) messages become Utterances; system messages are
  skipped. The public assistant becomes an AI speaker with the role ``"public assistant"``.
- The advice each participant got from their private assistant becomes Supports of that
  participant's PrivateAssistant: the advice before drafting (with an empty ``draft``) and the
  feedback on a draft (with that ``draft``). Each Support is also attached to the Utterance it
  replies to (the last chat message before the participant's turn).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable, Union

from convokit.model import Corpus, PrivateAssistant, Speaker, Support, Utterance

__all__ = ["traust_to_corpus", "SILENT_SUPPORT_TEXT"]

# what a private assistant "says" when it decides not to intervene (traust-sim's
# texts.ASSISTANT_NO_RESPONSE, the same text ConvoArena uses)
SILENT_SUPPORT_TEXT = "Nothing further to add at this point in the conversation."

# traust-sim backend type -> convokit.genai provider name
PROVIDERS = {"gemini": "gemini", "vllm": "local"}

MEDIATOR = "mediator"  # traust-sim's speaker name for the public assistant
CHAT_STAGE_ID = "chat-round-1"

# stop reasons for a conversation that ended on its own, rather than being cut off
COMPLETED_STOP_REASONS = {"utterance limit", "all ready to end"}

RunSource = Union[dict, str, os.PathLike]


def _load(run: RunSource) -> dict:
    if isinstance(run, dict):
        return run
    return json.loads(Path(run).read_text(encoding="utf-8"))


def _prompt_text(items) -> str:
    """Join the TEXT items of a traust-sim prompt into one string (context items are dropped,
    since ConvoKit adds the transcript itself when generating)."""
    return "".join(
        item.get("text", "") for item in items or [] if item.get("type") == "TEXT"
    ).strip()


def _generation_config(spec: dict | None, backend: dict | None, template: dict) -> dict:
    """Build a ConvoKit generation config from a traust-sim spec and backend config.

    ``template`` (the spec and backend, plus any IDs) is kept under ``"traust_sim"`` so the
    simulation can be recreated."""
    if not spec:
        return {}
    config = {"prompt": _prompt_text(spec.get("prompt"))}
    backend = backend or {}
    if backend.get("model"):
        config["model"] = backend["model"]
    if backend.get("type") in PROVIDERS:
        config["provider"] = PROVIDERS[backend["type"]]
    temperature = (spec.get("generation") or {}).get("temperature")
    if temperature is not None:
        config["temperature"] = temperature
    config["traust_sim"] = template
    return config


def _without_template(config: dict) -> dict:
    return {k: v for k, v in config.items() if k != "traust_sim"}


def _conversation_id(run: dict, index: int, used: set[str]) -> str:
    meta = run.get("setup", {}).get("metadata") or {}
    convo_id = meta.get("conversation_id")
    if not convo_id:
        pairing = meta.get("pairing_id") or meta.get("experiment") or "run"
        convo_id = f"{pairing}-r{meta.get('run', index + 1)}"
    base, n = convo_id, 2
    while convo_id in used:
        convo_id, n = f"{base}-{n}", n + 1
    used.add(convo_id)
    return convo_id


def _add_run(
    run: dict,
    convo_id: str,
    utterances: list[Utterance],
    convo_ai_meta: dict[str, dict],
    convo_meta: dict[str, dict],
    keep_silent_supports: bool,
) -> None:
    """Add one run's utterances, and its conversation's metadata, to the given collections."""
    setup = run.get("setup", {})
    debug = run.get("debug", {})
    meta = setup.get("metadata") or {}
    specs = debug.get("specs", {})
    agents_meta = meta.get("agents") or {}

    # speakers
    speakers: dict[str, Speaker] = {}
    alias: dict[str, str] = {}
    assistants: dict[str, PrivateAssistant] = {}
    for p in setup.get("participants", []):
        name = p["name"]
        speaker_id = f"{convo_id}-{name}"
        spec = specs.get(p["spec"]) if isinstance(p.get("spec"), str) else p.get("spec")
        agent = agents_meta.get(name) or {}
        ai_meta = {"role": "participant"}
        is_ai = spec is not None
        if is_ai:
            ai_meta["config"] = _generation_config(
                spec,
                p.get("backend"),
                {
                    "id": agent.get("id"),
                    "name": agent.get("name"),
                    "spec": spec,
                    "backend": p.get("backend"),
                },
            )
        speakers[name] = Speaker(id=speaker_id, is_ai=is_ai, ai_meta=ai_meta)
        alias[speaker_id] = name

        if p.get("assistant"):
            helper = p["assistant"]
            template = agent.get("assistant") or {}
            assistants[name] = PrivateAssistant(
                id=f"{speaker_id}-assistant",
                config=_generation_config(
                    helper.get("spec"),
                    helper.get("backend"),
                    {"id": template.get("id"), "name": template.get("name"), **helper},
                ),
                speakers=[speaker_id],
                conversation_id=convo_id,
            )

    public = setup.get("assistant")
    if public is not None:
        mediator_id = f"{convo_id}-{MEDIATOR}"
        template = meta.get("public_assistant") or {}
        speakers[MEDIATOR] = Speaker(
            id=mediator_id,
            is_ai=True,
            ai_meta={
                "role": "public assistant",
                "config": _generation_config(
                    public.get("spec"),
                    public.get("backend"),
                    {"id": template.get("id"), "name": template.get("name"), **public},
                ),
            },
        )
        alias[mediator_id] = (public.get("spec") or {}).get("name") or "Mediator"

    # utterances
    utt_id_at: dict[int, str] = {}  # message index -> id of the last utterance up to it
    convo_utts: dict[str, Utterance] = {}
    prev_id = None
    for i, message in enumerate(run.get("messages", [])):
        if message.get("role") == "system":
            if prev_id is not None:
                utt_id_at[i] = prev_id
            continue
        speaker = speakers.get(message["speaker"])
        if speaker is None:  # a message from someone not in the setup, e.g. added by hand
            speaker = speakers[message["speaker"]] = Speaker(
                id=f"{convo_id}-{message['speaker']}", ai_meta={"role": "participant"}
            )
            alias[speaker.id] = message["speaker"]

        utt_meta = {"stage_id": CHAT_STAGE_ID, "time": message.get("time")}
        for key in ("edited", "should_concede", "concession_score", "concession_reason"):
            if message.get(key) is not None:
                utt_meta[key] = message[key]
        if message.get("hidden"):
            utt_meta["hidden"] = True
        ai_meta = {}
        if speaker.ai_meta.get("config"):
            ai_meta["config"] = _without_template(speaker.ai_meta["config"])
        if message.get("explanation"):
            ai_meta["explanation"] = message["explanation"]

        utterance = Utterance(
            id=f"{convo_id}-u{i}",
            speaker=speaker,
            conversation_id=convo_id,
            reply_to=prev_id,
            timestamp=i,
            text=message.get("text", ""),
            meta=utt_meta,
            ai_meta=ai_meta,
        )
        utterances.append(utterance)
        convo_utts[utterance.id] = utterance
        prev_id = utterance.id
        utt_id_at[i] = prev_id

    # supports: each turn records the advice its participant got before drafting ("initial")
    # and, if the assistant had feedback on the draft, the draft and the feedback
    for n, turn in enumerate(debug.get("log", [])):
        record = turn.get("assistant")
        assistant = assistants.get(turn.get("speaker"))
        if not record or assistant is None:
            continue
        at = turn.get("at") or 0
        reply_to = utt_id_at.get(at - 1) if at > 0 else None
        found = [(1, record.get("initial"), "")]
        if record.get("feedback"):
            found.append((2, record["feedback"], record.get("draft") or ""))
        for kind, text, draft in found:
            if not text or (not keep_silent_supports and text == SILENT_SUPPORT_TEXT):
                continue
            assistant.supports.append(
                Support(
                    id=f"{assistant.id}-{n:04d}-{kind}",
                    text=text,
                    reply_to=reply_to,
                    draft=draft,
                    private_assistant_id=assistant.id,
                    timestamp=at,
                )
            )

    # each utterance also carries the supports replying to it
    for assistant in assistants.values():
        for support in assistant.supports:
            if support.reply_to in convo_utts:
                convo_utts[support.reply_to].supports = convo_utts[support.reply_to].supports + [
                    support
                ]

    choices = meta.get("block_choices") or {}
    stop_reason = run.get("stop_reason")
    stages = setup.get("stages") or []
    chat_stage = next((s for s in stages if s.get("kind") == "chat"), {})
    convo_meta[convo_id] = {
        "pairing_id": meta.get("pairing_id"),
        "experiment": meta.get("experiment"),
        "label": meta.get("label"),
        "run": meta.get("run"),
        "seed": setup.get("seed"),
        "description": chat_stage.get("primary_text", ""),
        "blocks": [{"name": name, "description": text} for name, text in choices.items()],
        "stop_reason": stop_reason,
        "completed": stop_reason in COMPLETED_STOP_REASONS,
    }
    convo_ai_meta[convo_id] = {"alias": alias, "private_assistants": list(assistants.values())}


def traust_to_corpus(
    runs: RunSource | Iterable[RunSource], keep_silent_supports: bool = True
) -> Corpus:
    """
    Convert one or more traust-sim runs into a ConvoKit Corpus, with one Conversation per run.

    Conversation IDs are the runs' ``conversation_id`` (``<pairing id>-b<n>-r<i>`` for runs
    from :func:`convokit.simulation.traust_sim.run_traust_sim`). Speaker IDs are
    ``<conversation id>-<name>`` (``<conversation id>-mediator`` for the public
    assistant), since traust-sim reuses the same animal names across conversations;
    ``convo.alias`` maps them back to the names used in the chat.

    Each Conversation's meta has the ``pairing_id``, the 1-based ``experiment`` number and its
    ``label``, the ``run`` number and ``seed``, the chat ``description`` and the ``blocks`` shown,
    the ``stop_reason`` (``"utterance limit"``, ``"all ready to end"``, ``"time limit"``,
    ``"stalled"``, ...), and whether it ``completed`` (ended by the utterance limit or because
    every agent was ready to end). Its ai_meta has the speaker aliases and the conversation's
    PrivateAssistants.

    Example::

        from pathlib import Path
        from convokit.simulation import traust_to_corpus

        # the run files kept by simulate(..., out_dir="sim_runs") or run_traust_sim(..., out_dir="sim_runs")
        corpus = traust_to_corpus(sorted(Path("sim_runs").glob("*.json")))

    :param runs: a run (the dict saved by ``traustsim.Simulation.save``, or the path to its JSON
        file), or an iterable of them
    :param keep_silent_supports: whether to keep the messages a private assistant sends when it
        decides not to intervene (``SILENT_SUPPORT_TEXT``)
    :return: the Corpus
    :raises ValueError: if the runs contain no chat messages
    """
    if isinstance(runs, (dict, str, os.PathLike)):
        runs = [runs]

    utterances: list[Utterance] = []
    convo_ai_meta: dict[str, dict] = {}
    convo_meta: dict[str, dict] = {}
    used: set[str] = set()
    for index, source in enumerate(runs):
        run = _load(source)
        convo_id = _conversation_id(run, index, used)
        _add_run(run, convo_id, utterances, convo_ai_meta, convo_meta, keep_silent_supports)

    if not utterances:
        raise ValueError("the runs contain no chat messages to build a corpus from")

    corpus = Corpus(utterances=utterances)
    corpus.has_ai = any(speaker.is_ai for speaker in corpus.iter_speakers())
    for convo in corpus.iter_conversations():
        for key, value in convo_meta.get(convo.id, {}).items():
            convo.meta[key] = value
        convo.ai_meta = convo_ai_meta.get(convo.id, {})
    return corpus
