import sys
import unittest
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.services.evaluator import (
    get_or_pair_info,
    calculate_or_paper_max_marks,
)


class TestOREvaluation(unittest.TestCase):

    def test_or_pair_info(self):
        # Pair 1: 1(a), 1(b) OR 2(a), 2(b)
        p1a, l1a, o1a = get_or_pair_info("1(a)")
        p1b, l1b, o1b = get_or_pair_info("1(b)")
        p2a, l2a, o2a = get_or_pair_info("2(a)")
        p2b, l2b, o2b = get_or_pair_info("2(b)")

        self.assertEqual(p1a, 1)
        self.assertEqual(p1b, 1)
        self.assertEqual(p2a, 1)
        self.assertEqual(p2b, 1)

        self.assertEqual(o1a, "A")
        self.assertEqual(o1b, "A")
        self.assertEqual(o2a, "B")
        self.assertEqual(o2b, "B")

        self.assertEqual(l1a, "Pair 1 (1(a)/1(b) OR 2(a)/2(b))")

        # Pair 2: 3(a), 3(b) OR 4(a), 4(b)
        p3a, _, o3a = get_or_pair_info("3(a)")
        p4a, _, o4a = get_or_pair_info("4(a)")
        self.assertEqual(p3a, 2)
        self.assertEqual(p4a, 2)
        self.assertEqual(o3a, "A")
        self.assertEqual(o4a, "B")

        # Pair 5: 9(a), 9(b) OR 10(a), 10(b)
        p9a, _, o9a = get_or_pair_info("9(a)")
        p10b, _, o10b = get_or_pair_info("10(b)")
        self.assertEqual(p9a, 5)
        self.assertEqual(p10b, 5)
        self.assertEqual(o9a, "A")
        self.assertEqual(o10b, "B")

    def test_calculate_or_paper_max_marks(self):
        # 5 pairs of OR questions (1a,1b vs 2a,2b ... 9a,9b vs 10a,10b), 10 marks each
        model_questions = [
            {"q_num": "1a", "max_marks": 10.0},
            {"q_num": "1b", "max_marks": 10.0}, # Q1 = 20
            {"q_num": "2a", "max_marks": 10.0},
            {"q_num": "2b", "max_marks": 10.0}, # Q2 = 20 -> Pair 1 max = 20

            {"q_num": "3a", "max_marks": 10.0},
            {"q_num": "3b", "max_marks": 10.0}, # Q3 = 20
            {"q_num": "4a", "max_marks": 10.0},
            {"q_num": "4b", "max_marks": 10.0}, # Q4 = 20 -> Pair 2 max = 20

            {"q_num": "5a", "max_marks": 10.0},
            {"q_num": "5b", "max_marks": 10.0},
            {"q_num": "6a", "max_marks": 10.0},
            {"q_num": "6b", "max_marks": 10.0}, # Pair 3 max = 20

            {"q_num": "7a", "max_marks": 10.0},
            {"q_num": "7b", "max_marks": 10.0},
            {"q_num": "8a", "max_marks": 10.0},
            {"q_num": "8b", "max_marks": 10.0}, # Pair 4 max = 20

            {"q_num": "9a", "max_marks": 10.0},
            {"q_num": "9b", "max_marks": 10.0},
            {"q_num": "10a", "max_marks": 10.0},
            {"q_num": "10b", "max_marks": 10.0}, # Pair 5 max = 20
        ]

        total_paper_max = calculate_or_paper_max_marks(model_questions, full_marks=100.0)
        # Should be 100 (5 pairs * 20), not 200 (naive sum of 20 questions)
        self.assertEqual(total_paper_max, 100.0)

    def test_subquestion_splitting(self):
        from app.services.question_parser import _split_subquestion_blocks

        sample_blocks = [
            {
                "q_num": "2a",
                "raw_header": "Q2a",
                "content": "Write short notes on Peer-to-Peer network families... b Discuss system attacks and threats to cyberspace resulting in 4 types of losses.",
                "start": 0,
                "end": 150,
            }
        ]

        split_results = _split_subquestion_blocks(sample_blocks)
        self.assertEqual(len(split_results), 2)
        self.assertEqual(split_results[0]["q_num"], "2a")
        self.assertEqual(split_results[1]["q_num"], "2b")
        self.assertIn("Discuss system attacks", split_results[1]["content"])


if __name__ == "__main__":
    unittest.main()
