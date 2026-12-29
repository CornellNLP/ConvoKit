import unittest

from convokit import Corpus, Speaker, Utterance

try:
    from convokit.utterance_likelihood import UtteranceLikelihood
except ImportError as e:
    raise unittest.SkipTest(str(e))


class FakeLikelihoodModel:
    tokenizer = None

    def transform(self, test_data, verbosity=5):
        previous_contexts, _ = test_data
        return [
            {utt_id: len(text) for utt_id, text in contexts.items()}
            for contexts in previous_contexts
        ]


class TestUtteranceLikelihood(unittest.TestCase):
    def setUp(self):
        speaker = Speaker(id="speaker")
        self.corpus = Corpus(
            utterances=[
                Utterance(id=f"{convo}{i}", speaker=speaker, conversation_id=f"{convo}0", text=text)
                for convo in "abc"
                for i, text in enumerate([convo, convo * 2])
            ]
        )

        def contexts(convo):
            return {utt.id: utt.text for utt in convo.iter_utterances()}

        self.transformer = UtteranceLikelihood(
            FakeLikelihoodModel(),
            previous_context_selector=contexts,
            future_context_selector=contexts,
        )

    def assert_labeled(self, corpus):
        for utt in corpus.iter_utterances():
            self.assertEqual(utt.meta["utterance_likelihood"], len(utt.text))

    def test_transform_multiple_conversations(self):
        self.assert_labeled(self.transformer.transform(self.corpus))

    def test_fit_transform(self):
        self.transformer.fit = lambda corpus, train_selector, val_selector: self.transformer
        self.assert_labeled(self.transformer.fit_transform(self.corpus))

    def test_summarize(self):
        self.transformer.transform(self.corpus)
        self.transformer.summarize(self.corpus, top_sample_size=1, bottom_sample_size=1)


if __name__ == "__main__":
    unittest.main()
