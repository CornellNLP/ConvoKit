ConvoKit AI Simulation
======================

ConvoKit AI Simulation runs conversations between AI agents, as set up for
`ConvoArena <https://github.com/CornellNLP/ConvoArena>`_, a platform for online conversation
experiments with humans and AI agents, and returns them as a ConvoKit corpus with
:doc:`AI fields <convokitai>`. The conversations can include an AI mediator that speaks in the chat and private assistants
that privately help individual participants.

A simulation is described by a simulation YAML that defines the conversational scenario: the nature and topic of the discussion, and how agents, mediators and assistants behave. This YAML can be customized and tested using the `Simulation Factory <https://traust.infosci.cornell.edu/simulation-factory/login>`_.
See the `simulation demo <https://github.com/CornellNLP/ConvoKit/blob/master/convokit/simulation/simulation_demo.ipynb>`_
for a complete example with a mediator and a private assistant.

Simulations run either:

* **locally** (the default), with `traust-sim <https://github.com/CornellNLP/traust-sim>`_ in a
  container on your machine; or
* **on your own ConvoArena deployment**, using an API key from its web interface (see the
  `Firebase setup guide <https://cornellnlp.github.io/ConvoArena/developers/firebase-setup>`_).

Installation
------------

Install ConvoKit with its simulation dependencies::

    pip install "convokit[simulation]"

Running locally also requires:

* A `Gemini API key <https://ai.google.dev/gemini-api/docs/api-key>`_.
* A container runtime: `Docker <https://docs.docker.com/get-docker/>`_ or
  `Podman <https://podman.io/docs/installation>`_. On Linux without either (e.g. Google Colab),
  `udocker <https://github.com/indigo-dc/udocker>`_ is downloaded and used automatically.

Setting up your computer
------------------------

Only needed to run simulations locally. ``simulate`` uses Docker if ``docker info`` succeeds,
otherwise Podman if ``podman info`` succeeds, otherwise udocker (Linux only).

Windows
^^^^^^^

Use one of:

* **Docker Desktop:** install `Docker Desktop for Windows <https://docs.docker.com/desktop/setup/install/windows-install/>`_
  (keep the default **Use WSL 2** setting), start it, and check that ``docker info`` succeeds in a
  new terminal. It must be running whenever you run a simulation, in Linux-containers mode (the
  default).
* **Podman:** install it from the `Podman releases page <https://github.com/containers/podman/releases>`_
  (``podman-*-setup.exe``), then, in a new terminal::

      podman machine init
      podman machine start
      podman info

  After restarting your computer, run ``podman machine start`` again.

macOS
^^^^^

Use one of:

* **Docker Desktop:** install `Docker Desktop for Mac <https://docs.docker.com/desktop/setup/install/mac-install/>`_,
  start it, and check that ``docker info`` succeeds.
* **Podman:**

  .. code-block:: bash

      brew install podman
      podman machine init
      podman machine start
      podman info

  After restarting your Mac, run ``podman machine start`` again.

Linux
^^^^^

Use one of:

* **Docker Engine** (`instructions <https://docs.docker.com/engine/install/>`_), with yourself in the
  ``docker`` group so it runs without ``sudo``::

      sudo usermod -aG docker $USER   # then log out and back in
      docker info

* **Podman:** e.g. ``sudo apt install podman`` or ``sudo dnf install podman``.
* **Neither:** nothing to install; udocker is downloaded on the first run.

Google Colab
^^^^^^^^^^^^

Nothing to install; udocker is used automatically.

Checking your setup
^^^^^^^^^^^^^^^^^^^

Run a simulation with a scripted fake model, which needs no Gemini key:

.. code-block:: python

    from convokit.simulation import simulate

    corpus = simulate(sim_yaml="simulation.yaml", fake=True)

Quick start
-----------

.. code-block:: python

    from convokit.simulation import simulate

    corpus = simulate(gemini_api_key="...", sim_yaml="simulation.yaml")
    corpus.print_summary_stats()

``gemini_api_key`` can be left out if the ``GEMINI_API_KEY`` environment variable is set.

To continue an existing conversation from any ConvoKit corpus instead, pass it as
``conversation``. Each speaker becomes an agent with the same name, except that a speaker whose
``ai_meta["role"]`` is ``"mediator"``, ``"public assistant"``, ``"facilitator"`` or ``"moderator"``
becomes the mediator. The conversation needs at least two other speakers. ``num_utterances`` new
messages are generated after the existing ones, and the returned corpus has one conversation
per run: the original utterances (``meta["simulated"] == False``) followed by the generated ones
(``meta["simulated"] == True``). Continuing a conversation only runs locally (see the
`continuation demo <https://github.com/CornellNLP/ConvoKit/blob/master/convokit/simulation/continuation_demo.ipynb>`_):

.. code-block:: python

    from convokit import Corpus, download

    convo = Corpus(filename=download("habermas-machine-corpus")).random_conversation()
    continued = simulate(gemini_api_key="...", conversation=convo, num_utterances=5)

To run on your own ConvoArena deployment instead, create an API key in its web interface
(**Settings → API Keys**), save your Gemini key on the same page, and run:

.. code-block:: python

    corpus = simulate(sim_yaml="simulation.yaml", project_id="my-convoarena", dl_api_key="dlb_live_...")

Analyzing a simulation
----------------------

A simulation returns an ordinary ConvoKit corpus, so any ConvoKit tool can analyze it. These demos
show two analyses:

* `Speaker engagement <https://github.com/CornellNLP/ConvoKit/blob/master/convokit/genai/example/speaker_engagement_demo.ipynb>`_:
  uses ``LLMPromptTransformer`` to rate how engaged each participant was, checks the ratings against
  how much each participant wrote, and compares engagement across pairings (for example, with and
  without a mediator).
* `Human vs. AI conversation dynamics <https://github.com/CornellNLP/ConvoKit/blob/master/convokit/convo_similarity/examples/human_vs_ai_condyns.ipynb>`_:
  uses SCD and ConDynS to compare how AI conversations unfold with how human conversations on the
  same task unfold.

To run them on your own simulation, save the corpus:

.. code-block:: python

    corpus.dump("my_simulation_corpus", base_path=".")

Then set ``CORPUS_PATH`` (engagement demo) or ``AI_CORPUS_PATH`` (dynamics demo) at the top of the
notebook to ``"my_simulation_corpus"``. Without your own corpus, both demos run on the
:doc:`LLM Facilitation corpus <llm-facilitation>`, and the dynamics demo simulates AI groups that
get the same task and information as the human groups.

API reference
-------------

.. automodule:: convokit.simulation.simulation
    :members:

.. automodule:: convokit.simulation.create_simulation
    :members: create_simulation, FirebaseBackend, load_simulation_config

.. automodule:: convokit.simulation.continue_conversation
    :members: continue_conversation, conversation_to_sim_yaml

.. automodule:: convokit.simulation.traust_sim
    :members: run_traust_sim, TraustSimError

.. automodule:: convokit.simulation.traust_to_corpus
    :members: traust_to_corpus

.. automodule:: convokit.simulation.export_to_corpus
    :members:
