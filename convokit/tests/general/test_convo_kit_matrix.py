import unittest

import numpy as np
from scipy.sparse import csr_matrix

from convokit.model import ConvoKitMatrix


class TestConvoKitMatrix(unittest.TestCase):
    def test_to_dict_includes_each_feature_for_sparse_and_dense_vectors(self):
        counts = np.array([[3, 0, 5], [0, 0, 0]])
        for matrix in (counts, csr_matrix(counts)):
            with self.subTest(matrix_type=type(matrix)):
                vectors = ConvoKitMatrix("words", matrix, ids=["u1", "u2"], columns=["a", "b", "c"])
                self.assertEqual(
                    vectors.to_dict(),
                    {"u1": {"a": 3, "b": 0, "c": 5}, "u2": {"a": 0, "b": 0, "c": 0}},
                )
