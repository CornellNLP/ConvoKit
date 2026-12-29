"""Continue an existing ConvoKit conversation with AI agents (traust-sim).

The conversation can come from any corpus (e.g. the Habermas Machine corpus), not only from a
simulation. :func:`conversation_to_sim_yaml` turns it into a simulation YAML:

- Every speaker becomes an agent with the same name (``convo.alias``, or the speaker ID, or
  ``Participant <n>`` for an opaque ID such as ``1788a6f444``). An
  agent's prompt has the conversation's topic (from ``convo.meta``), its own earlier messages
  (so it keeps the same views and style), and the chat so far. A speaker that was an AI with a
  generation config (``speaker.ai_meta["config"]["prompt"]``) starts from its own prompt.
- The first speaker whose ``ai_meta["role"]`` is ``"public assistant"``, ``"mediator"``,
  ``"facilitator"`` or ``"moderator"`` becomes the mediator.
- Speakers with the role ``"system"`` don't get a seat; their messages are added to the chat's
  description.
- The YAML's ``continuation`` entry holds the transcript, which traust-sim posts as it was before
  generating ``num_utterances`` new messages.

:func:`continue_conversation` runs it and returns a Corpus with the original messages followed
by the generated ones.
"""

from __future__ import annotations

import os
import re
from typing import Optional

from convokit.model import Conversation, Corpus, Speaker, Utterance
from .traust_sim import DEFAULT_TRAUST_IMAGE, run_traust_sim

__all__ = ["continue_conversation", "conversation_to_sim_yaml"]

DEFAULT_MODEL = "gemini-3-flash-preview"
MEDIATOR = "mediator"  # traust-sim's speaker name for the public assistant
MEDIATOR_ROLES = {"public assistant", "mediator", "facilitator", "moderator"}
SYSTEM_ROLES = {"system"}
# convo.meta keys tried, in order, for the conversation's topic
TOPIC_KEYS = ("topic", "title", "question", "statement", "prompt", "description")
TOPIC_BLOCK = "Topic"
OWN_MESSAGES = 3  # how many of a speaker's earlier messages its prompt quotes
OWN_MESSAGE_CHARS = 600
COMPLETED_STOP_REASONS = {"max_new", "utterance limit", "all ready to end"}


def _role(speaker: Speaker) -> str:
    return str((speaker.ai_meta or {}).get("role") or "").lower()


def _topic(conversation: Conversation, topic: Optional[str]) -> str:
    if topic:
        return topic
    for key in TOPIC_KEYS:
        value = conversation.meta.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _seat_names(speakers: list[Speaker], alias: dict) -> dict[str, str]:
    """Speaker ID -> a unique name for traust-sim ("mediator" is reserved for the mediator)."""
    names: dict[str, str] = {}
    used = {MEDIATOR}
    for i, speaker in enumerate(speakers, 1):
        base = str(alias.get(speaker.id) or "").strip()
        if not base:
            # an opaque ID (e.g. "1788a6f444") makes a poor name to prompt an agent with
            opaque = re.fullmatch(r"[0-9a-fA-F-]{8,}|[0-9]+", speaker.id)
            base = f"Participant {i}" if opaque else speaker.id.strip() or f"Participant {i}"
        name, n = base, 2
        while name.lower() in used:
            name, n = f"{base} ({n})", n + 1
        used.add(name.lower())
        names[speaker.id] = name
    return names


def _quote(texts: list[str]) -> str:
    def short(text: str) -> str:
        text = " ".join(text.split())
        return text if len(text) <= OWN_MESSAGE_CHARS else text[:OWN_MESSAGE_CHARS] + "..."

    return "\n".join(f'- "{short(t)}"' for t in texts[-OWN_MESSAGES:])


def _agent(name: str, speaker: Speaker, own: list[str], topic: str, model: str, temperature: float):
    own_prompt = ((speaker.ai_meta or {}).get("config") or {}).get("prompt")
    items = [
        {
            "type": "TEXT",
            "text": own_prompt or f"You are {name}, a participant in an online conversation.",
        }
    ]
    if topic:
        items += [
            {"type": "TEXT", "text": "The conversation is about:"},
            {"type": "BLOCK", "name": TOPIC_BLOCK},
        ]
    if own:
        items.append(
            {
                "type": "TEXT",
                "text": f"Messages you ({name}) wrote earlier in this conversation; "
                f"keep the same views, tone and writing style:\n{_quote(own)}",
            }
        )
    items += [
        {"type": "CONTEXT", "context": "current"},
        {
            "type": "TEXT",
            "text": f"Continue the conversation as {name}: write your next message, replying to "
            "what the others have said. Match the length and style of your earlier "
            "messages, and don't repeat yourself.",
        },
    ]
    return {
        "name": name,
        "content": {
            "persona": {"id": name, "name": name},
            "model": {"apiType": "GEMINI", "modelName": model},
            "generation": {"temperature": temperature},
            "chatSettings": {"promptMap": {"message": {"order": 1, "prompt": items}}},
        },
    }


def _mediator(speaker: Speaker, own: list[str], topic: str, model: str, temperature: float):
    own_prompt = ((speaker.ai_meta or {}).get("config") or {}).get("prompt")
    items = [
        {"type": "TEXT", "text": own_prompt or "You are the mediator of an online conversation."}
    ]
    if topic:
        items += [
            {"type": "TEXT", "text": "The conversation is about:"},
            {"type": "BLOCK", "name": TOPIC_BLOCK},
        ]
    if own:
        items.append(
            {
                "type": "TEXT",
                "text": "Messages you wrote earlier in this conversation; keep the same "
                f"role and style:\n{_quote(own)}",
            }
        )
    items += [
        {"type": "CONTEXT", "context": "current"},
        {
            "type": "TEXT",
            "text": "Help the participants understand each other and make progress. Only step in "
            "when it helps; keep your message short.",
        },
    ]
    return {
        "name": "Mediator",
        "content": {
            "persona": {"id": MEDIATOR, "name": "Mediator"},
            "model": {"apiType": "GEMINI", "modelName": model},
            "generation": {"temperature": temperature},
            "chat_settings": {"can_self_trigger_calls": True},
            "min_participant_messages_before_responding": 2,
            "structured_output": {
                "message_field": "response",
                "explanation_field": "explanation",
                "schema": {
                    "explanation": {
                        "type": "STRING",
                        "description": "1-2 sentences explaining your message.",
                    },
                    "response": {"type": "STRING", "description": "Your chat message."},
                },
            },
            "prompt": [{"id": i, **item} for i, item in enumerate(items)],
        },
    }


def conversation_to_sim_yaml(
    conversation: Conversation,
    num_utterances: int = 5,
    *,
    topic: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.7,
    max_history: Optional[int] = None,
    max_time: float = 10,
) -> dict:
    """Build the simulation YAML (as a dict) that continues ``conversation``.

    See the module documentation for how speakers, the topic and the transcript are used.

    :param conversation: the conversation to continue (from any ConvoKit corpus)
    :param num_utterances: how many new messages to generate (mediator messages count)
    :param topic: the conversation's topic; by default the first of ``convo.meta["topic"]``,
        ``"title"``, ``"question"``, ``"statement"``, ``"prompt"`` or ``"description"`` that is set
    :param model: the Gemini model every agent uses
    :param temperature: sampling temperature
    :param max_history: only show the agents the last this many messages (default: all)
    :param max_time: minutes after which the continuation stops, even if it is not done
    :return: the simulation config, with a ``continuation`` entry holding the transcript
    :raises ValueError: if the conversation has fewer than two speakers who can be simulated
    """
    if num_utterances < 1:
        raise ValueError("num_utterances must be at least 1")
    utterances = conversation.get_chronological_utterance_list()
    alias = dict(getattr(conversation, "alias", None) or {})
    topic = _topic(conversation, topic)

    system = [u for u in utterances if _role(u.speaker) in SYSTEM_ROLES]
    chat = [u for u in utterances if _role(u.speaker) not in SYSTEM_ROLES]
    if max_history is not None:
        chat = chat[-max_history:] if max_history > 0 else []

    # seats, in order of first message
    speakers: dict[str, Speaker] = {}
    for utt in utterances:
        if _role(utt.speaker) not in SYSTEM_ROLES:
            speakers.setdefault(utt.speaker.id, utt.speaker)
    mediator = next((s for s in speakers.values() if _role(s) in MEDIATOR_ROLES), None)
    participants = [s for s in speakers.values() if mediator is None or s.id != mediator.id]
    if len(participants) < 2:
        raise ValueError(
            f"conversation {conversation.id} has {len(participants)} participant(s) besides any "
            "mediator; continuing it needs at least 2"
        )
    names = _seat_names(participants, alias)

    def own(speaker: Speaker) -> list[str]:
        return [u.text for u in chat if u.speaker.id == speaker.id and u.text]

    agents = {
        f"speaker-{i}": _agent(names[s.id], s, own(s), topic, model, temperature)
        for i, s in enumerate(participants)
    }
    members = [{"participant": key, "assistant": None} for key in agents]
    definitions = {"agents": agents, "mediators": {}, "assistants": {}}
    if mediator is not None:
        definitions["mediators"][MEDIATOR] = _mediator(
            mediator, own(mediator), topic, model, temperature
        )
        members.insert(0, {"participant": f"mediator:{MEDIATOR}", "assistant": None})

    # the chat's description: convo.meta["description"] (unless it is the topic), then any
    # system messages (e.g. instructions shown to the participants)
    description = []
    meta_description = conversation.meta.get("description")
    if isinstance(meta_description, str) and meta_description.strip() not in ("", topic):
        description.append(meta_description.strip())
    description += [u.text.strip() for u in system if u.text and u.text.strip() != topic]
    mediator_id = mediator.id if mediator is not None else None
    history = [
        {
            "speaker": MEDIATOR if u.speaker.id == mediator_id else names[u.speaker.id],
            "text": u.text,
            "utterance_id": u.id,
        }
        for u in chat
        if u.text
    ]
    return {
        "description": "\n".join(d for d in description if d),
        "blocks": [{"name": TOPIC_BLOCK, "descriptions": [topic]}] if topic else [],
        "max_utterance": min(50, len(history) + num_utterances),
        "max_time": max_time,
        "pairings": [{"id": "continuation", "members": members}],
        "definitions": definitions,
        "continuation": {
            "conversation_id": conversation.id,
            "names": [names[s.id] for s in participants],
            "speaker_ids": {
                **{names[s.id]: s.id for s in participants},
                **({MEDIATOR: mediator.id} if mediator is not None else {}),
            },
            "history": history,
            "max_new": num_utterances,
        },
    }


def _generation_config(definition: dict) -> dict:
    content = definition["content"]
    prompt = content.get("prompt") or content["chatSettings"]["promptMap"]["message"]["prompt"]
    return {
        "prompt": "".join(i.get("text", "") for i in prompt if i.get("type") == "TEXT").strip(),
        "model": content["model"]["modelName"],
        "provider": "gemini",
        "temperature": content["generation"]["temperature"],
    }


def _continued_corpus(conversation: Conversation, config: dict, runs: list[dict]) -> Corpus:
    """The original conversation followed by each run's generated messages, one Conversation
    per run (``<conversation id>-cont<run>``)."""
    cont = config["continuation"]
    by_name = {}
    for key, definition in config["definitions"]["agents"].items():
        by_name[definition["name"]] = _generation_config(definition)
    if MEDIATOR in config["definitions"]["mediators"]:
        by_name[MEDIATOR] = _generation_config(config["definitions"]["mediators"][MEDIATOR])

    originals = conversation.get_chronological_utterance_list()
    speakers = {
        s.id: Speaker(id=s.id, meta=dict(s.meta), is_ai=s.is_ai, ai_meta=dict(s.ai_meta or {}))
        for s in (u.speaker for u in originals)
    }
    alias = dict(getattr(conversation, "alias", None) or {})
    for name, speaker_id in cont["speaker_ids"].items():
        alias.setdefault(speaker_id, "Mediator" if name == MEDIATOR else name)

    utterances, convo_meta = [], {}
    for run in sorted(runs, key=lambda r: (r.get("setup", {}).get("metadata") or {}).get("run", 0)):
        number = (run.get("setup", {}).get("metadata") or {}).get("run", len(convo_meta) + 1)
        cid = f"{conversation.id}-cont{number}"
        ids = {u.id: f"{cid}-{u.id}" for u in originals}
        position = 0
        prev = None
        for u in originals:
            utterances.append(
                Utterance(
                    id=ids[u.id],
                    speaker=speakers[u.speaker.id],
                    conversation_id=cid,
                    reply_to=ids.get(u.reply_to),
                    timestamp=position,
                    text=u.text,
                    meta={
                        **dict(u.meta),
                        "original_id": u.id,
                        "original_timestamp": u.timestamp,
                        "simulated": False,
                    },
                    ai_meta=dict(u.ai_meta or {}),
                )
            )
            prev, position = ids[u.id], position + 1

        new = run.get("messages", [])[len(cont["history"]) :]
        for k, message in enumerate(m for m in new if m.get("role") != "system"):
            speaker_id = cont["speaker_ids"].get(message["speaker"])
            if speaker_id is None:
                continue
            ai_meta = {"config": by_name.get(message["speaker"], {})}
            if message.get("explanation"):
                ai_meta["explanation"] = message["explanation"]
            utt_id = f"{cid}-sim{k + 1}"
            utterances.append(
                Utterance(
                    id=utt_id,
                    speaker=speakers[speaker_id],
                    conversation_id=cid,
                    reply_to=prev,
                    timestamp=position,
                    text=message.get("text", ""),
                    meta={"simulated": True},
                    ai_meta=ai_meta,
                )
            )
            prev, position = utt_id, position + 1

        stop_reason = run.get("stop_reason")
        convo_meta[cid] = {
            **dict(conversation.meta),
            "original_conversation_id": conversation.id,
            "run": number,
            "num_simulated": len(new),
            "stop_reason": stop_reason,
            "completed": stop_reason in COMPLETED_STOP_REASONS,
        }

    corpus = Corpus(utterances=utterances)
    corpus.has_ai = True
    for convo in corpus.iter_conversations():
        for key, value in convo_meta[convo.id].items():
            convo.meta[key] = value
        convo.ai_meta = {"alias": alias, "private_assistants": []}
    corpus.ai_meta = {"simulation_config": config}
    return corpus


def continue_conversation(
    conversation: Conversation,
    gemini_api_key: str | None = None,
    num_utterances: int = 5,
    *,
    runs: int = 1,
    topic: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.7,
    max_history: Optional[int] = None,
    max_time: float = 10,
    seed: int = 0,
    fake: bool = False,
    image: str = DEFAULT_TRAUST_IMAGE,
    runtime: str | None = None,
    max_concurrent: int = 4,
    out_dir: str | os.PathLike[str] | None = None,
    wait_timeout: float | None = None,
) -> Corpus:
    """Generate ``num_utterances`` more messages for ``conversation`` with traust-sim.

    Example::

        from convokit import Corpus, download
        from convokit.simulation import continue_conversation

        corpus = Corpus(filename=download("habermas-machine-corpus"))
        convo = corpus.random_conversation()
        continued = continue_conversation(convo, gemini_api_key="...", num_utterances=5)
        # the same as simulate(gemini_api_key="...", conversation=convo, num_utterances=5)

    :param conversation: the conversation to continue (from any ConvoKit corpus)
    :param gemini_api_key: Gemini API key; defaults to the ``GEMINI_API_KEY`` environment
        variable (not needed with ``fake=True``)
    :param num_utterances: how many new messages to generate (mediator messages count)
    :param runs: how many independent continuations to generate (seeds ``seed``, ``seed + 1``, ...)
    :param topic: the conversation's topic, if it isn't in ``convo.meta`` (see
        :func:`conversation_to_sim_yaml`)
    :param model: the Gemini model every agent uses
    :param temperature: sampling temperature
    :param max_history: only show the agents the last this many messages (default: all)
    :param max_time: minutes after which a continuation stops, even if it is not done
    :param seed: base random seed (who speaks next)
    :param fake: use traust-sim's scripted fake model instead of Gemini (no API calls)
    :param image: the traust-sim image to run
    :param runtime: ``"docker"``, ``"podman"`` or ``"udocker"``; by default the first that works
    :param max_concurrent: how many continuations run at the same time
    :param out_dir: directory to also keep traust-sim's raw run files in
        (``<out_dir>/<conversation id>.json``, see :func:`convokit.simulation.traust_sim.run_traust_sim`)
    :param wait_timeout: seconds after which the container is stopped
    :return: a Corpus with one Conversation per run (``<conversation id>-cont<run>``): the
        original utterances (``meta["simulated"] == False``, original ID in
        ``meta["original_id"]``) followed by the generated ones (``meta["simulated"] == True``,
        with the generation config in ``ai_meta["config"]``). Speakers keep their IDs, metadata
        and ``is_ai``. Each Conversation's meta is the original's plus
        ``original_conversation_id``, ``run``, ``num_simulated``, ``stop_reason`` and
        ``completed``; ``corpus.ai_meta["simulation_config"]`` holds the generated YAML.
    """
    config = conversation_to_sim_yaml(
        conversation,
        num_utterances,
        topic=topic,
        model=model,
        temperature=temperature,
        max_history=max_history,
        max_time=max_time,
    )
    results = run_traust_sim(
        config,
        gemini_api_key,
        runs=runs,
        seed=seed,
        fake=fake,
        image=image,
        runtime=runtime,
        max_concurrent=max_concurrent,
        out_dir=out_dir,
        wait_timeout=wait_timeout,
    )
    return _continued_corpus(conversation, config, results)
