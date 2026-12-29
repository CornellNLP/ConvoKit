LLM Facilitation Corpus
=======================

A dataset of 332 online group decision-making chats from a pre-registered experiment comparing
facilitation by a large language model (GPT-4o), a human facilitator, a one-time message, and no
facilitation. Groups of five participants chat to choose which of three fictional cities
(Eldoron, Myloria, Cragnio) should host an international sporting event. The task is a *hidden
profile*: each participant holds a different subset of facts about the cities, so the group can
only find the best option if members share what they know.

Each group was assigned one of four treatments:

* **None**: no facilitation.
* **Message**: a one-time message prompting participants to share information.
* **Human**: a human facilitator in the chat.
* **LLM**: a GPT-4o facilitator that receives the transcript at regular intervals and posts
  messages to the group.

The corpus uses the :doc:`ConvoKit AI fields <convokitai>`: the LLM facilitator is an AI speaker
with the role ``"public assistant"``, and its system prompt, model and the full request and
rationale behind each of its messages are stored in ``ai_meta``.

A full description of the study can be found here:
`Mohammed Alsobay, David M. Rothschild, Jake M. Hofman, and Daniel G. Goldstein. 2025. Bringing Everyone to the Table: An Experimental Study of LLM-Facilitated Group Decision Making. To appear at ACM CSCW 2026. <https://arxiv.org/abs/2508.08242>`_

Please cite this paper when using the corpus in your research:

| @article{alsobay2025bringing,
|     title={Bringing Everyone to the Table: An Experimental Study of LLM-Facilitated Group Decision Making},
|     author={Alsobay, Mohammed and Rothschild, David M. and Hofman, Jake M. and Goldstein, Daniel G.},
|     journal={arXiv preprint arXiv:2508.08242},
|     year={2025}}

Example usage: `LLM facilitation demo <https://github.com/CornellNLP/ConvoKit/blob/master/datasets/llm-facilitation-corpus/llm_facilitation_demo.ipynb>`_.

Dataset details
---------------

Speaker-level information
^^^^^^^^^^^^^^^^^^^^^^^^^

Speakers are the participants (1,642), human facilitators (88) and AI facilitators (77, in the
LLM games). Participants are named by color (``Pink``, ``Blue``, ...), and ``convo.alias`` maps
speaker IDs to these names.

For participants and human facilitators, the metadata includes:

* name: the color name shown in the chat
* game_role: ``"participant"`` or ``"facilitator"``
* participant_id: the platform's participant ID
* game_id: ID of the game (the conversation ID)
* hex_code: the hex color of the speaker's name
* treatment_name: the group's treatment (see ``treatment_labels`` at the corpus level)
* ended: how the game ended for the speaker (``"game ended"`` or ``"game terminated"``)
* selected_option: the city the speaker selected
* agreement: the speaker's agreement score (0–100)
* subjective_survey: post-task survey answers about the group and the facilitator (e.g.
  ``groupProductive``, ``facilitatorSharing``, ``facilitatorPreference``, and free-text comments)
* tlx_survey: NASA-TLX workload ratings (``tlxMentalDemand``, ``tlxEffort``, ...)
* exp_feedback: free-text feedback on the experiment
* player_content: the task brief and the facts given to this speaker

AI facilitators have ``is_ai == True`` and the metadata ``name``, ``game_role``, ``game_id`` and
``platform_sender_id``. Their ``ai_meta`` holds:

* role: ``"public assistant"``
* config: the facilitator's generation config: ``prompt`` (the system prompt), ``model``,
  ``response_format``, ``request_interval_sec`` and ``require_llm_message``

Utterance-level information
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Each conversation is a single reply chain: every utterance replies to the previous message. Each
utterance has:

* id, conversation_id, reply_to, speaker, timestamp, text: the standard ConvoKit fields
* meta:

  * phase: ``"intro"`` (a 1-minute introduction) or ``"task"`` (the ~10-minute decision task)
  * message_index: position of the message in the chat
  * client_ts, server_ts: client and server timestamps (ms)
  * time_since_task_start_min: minutes since the task phase started (``None`` in the intro)
  * facts_mentioned: IDs of the facts the message refers to (``E1``–``E10``, ``M1``–``M10``,
    ``C1``–``C10``; task phase only)
  * llm_call: for AI facilitator messages, the log entry of the model call that produced it

Messages from the AI facilitator also have ``ai_meta``:

* config: the full model request (``model`` and ``messages``)
* rationale: the model's stated reason for the message

Conversation-level information
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Each conversation is one game. Its metadata includes:

* treatment_name, treatment_label: the treatment, as its full name and its short label
  (``None``, ``Message``, ``Human`` or ``LLM``)
* treatment: the treatment settings (facilitation type, game duration, player count, LLM request
  interval, ...)
* batch_id, group_id: platform IDs
* actual_player_count: number of participants who played
* task_start_time, deadline: start and end of the task phase (ms)
* ended_reason, status, terminated: how the game ended
* general_info: the task brief shared with every participant
* player_ids: speaker IDs of the participants
* silent_players: participants who sent no messages, with their speaker information
* group_selection: the city the group chose
* approved_submissions: number of approved participant submissions
* valid_data: whether the group meets the paper's inclusion criteria (281 of 332 groups)
* llm_log: for LLM games, every scheduled facilitator request, whether it was made and succeeded,
  and whether a message was added

``convo.ai_meta["alias"]`` maps speaker IDs to their names in the chat.

Corpus-level information
^^^^^^^^^^^^^^^^^^^^^^^^

* source: the study the data comes from
* treatment_labels: the mapping from treatment names to the short labels
* facts: the 30 facts used in the task, each with the city it is about (``sports_option``), its
  ``polarity`` (positive, neutral or negative), its ``visibility`` (``Public``: given to every
  participant, ``Shared``: given to a few, ``Private``: given to one), which participants hold it
  (``sports_players``), its text (``sports_info``) and its dimension (``sports_dims``)

Usage
-----

To download directly with ConvoKit:

>>> from convokit import Corpus, download
>>> corpus = Corpus(filename=download("llm-facilitation-corpus"))

Statistics about the dataset:

* Number of conversations (games): 332 (281 valid)
* Groups per treatment: None 81, Message 82, Human 89, LLM 80
* Number of speakers: 1,807 (77 AI)
* Number of utterances: 19,331 (3,348 intro, 15,983 task)
* Average length of an utterance: 10 tokens

Because the AI facilitator is marked as a ``"public assistant"`` and names are in
``convo.alias``, the corpus works directly with :doc:`ConvoKit AI Evaluation <convokitAIEvaluation>`.

The authors also released their experimental platform, the Group-AI Interaction Laboratory
(GRAIL), as an open-source tool; see the paper for details.
