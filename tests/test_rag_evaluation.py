import unittest

from src.rag.evaluation import ndcg_at_k, reciprocal_rank, rouge_l_f1, token_f1


class RAGEvaluationMetricTests(unittest.TestCase):
    def test_token_f1_rewards_exact_answer(self):
        self.assertEqual(token_f1("apply 2 g per litre", "apply 2 g per litre"), 1.0)
        self.assertEqual(token_f1("unrelated", "apply 2 g per litre"), 0.0)

    def test_rouge_l_uses_word_order(self):
        ordered = rouge_l_f1("apply neem oil", "apply neem oil")
        reordered = rouge_l_f1("oil neem apply", "apply neem oil")
        self.assertEqual(ordered, 1.0)
        self.assertLess(reordered, ordered)

    def test_rank_metrics_reward_earlier_evidence(self):
        self.assertEqual(reciprocal_rank([1]), 1.0)
        self.assertEqual(reciprocal_rank([3]), 1 / 3)
        self.assertGreater(ndcg_at_k([1], 5), ndcg_at_k([3], 5))


if __name__ == "__main__":
    unittest.main()
