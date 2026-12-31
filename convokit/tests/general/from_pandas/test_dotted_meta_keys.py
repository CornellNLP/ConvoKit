import unittest

import pandas as pd

from convokit import Corpus, Speaker, Utterance


def _utterances_df():
    return pd.DataFrame(
        {
            "id": ["1", "2"],
            "speaker": ["a", "b"],
            "conversation_id": ["1", "1"],
            "reply_to": [None, "1"],
            "timestamp": [0, 1],
            "text": ["hello", "hi"],
            "meta.score.raw": [5, 6],
            "meta.ok": [1, 2],
        }
    )


class TestDottedMetadataKeys(unittest.TestCase):
    def test_from_pandas_keeps_dots_in_metadata_keys(self):
        corpus = Corpus.from_pandas(_utterances_df())
        meta = corpus.get_utterance("1").meta
        self.assertEqual(meta["score.raw"], 5)
        self.assertEqual(meta["ok"], 1)
        self.assertNotIn("score", meta)

    def test_dataframe_round_trip_keeps_dotted_metadata_keys(self):
        speaker = Speaker(id="a")
        utt = Utterance(
            id="1",
            speaker=speaker,
            conversation_id="1",
            reply_to=None,
            timestamp=0,
            text="hello",
            meta={"score.raw": 5},
        )
        corpus = Corpus(utterances=[utt])
        df = corpus.get_utterances_dataframe().reset_index()
        self.assertIn("meta.score.raw", df.columns)
        rebuilt = Corpus.from_pandas(df)
        self.assertEqual(rebuilt.get_utterance("1").meta["score.raw"], 5)

    def test_update_metadata_from_df_keeps_dots_in_metadata_keys(self):
        corpus = Corpus.from_pandas(
            _utterances_df()[["id", "speaker", "conversation_id", "reply_to", "timestamp", "text"]]
        )
        speakers_df = pd.DataFrame({"id": ["a", "b"], "meta.role.primary": ["x", "y"]})
        corpus.update_metadata_from_df("speaker", speakers_df)
        self.assertEqual(corpus.get_speaker("a").meta["role.primary"], "x")


if __name__ == "__main__":
    unittest.main()
