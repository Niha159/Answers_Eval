import unittest
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.services.question_parser import parse_model_questions, parse_student_answers
from app.services.evaluator import get_or_pair_info, generate_question_feedback


class TestFullPipeline(unittest.TestCase):

    def test_model_question_parsing(self):
        sample_model_text = """
        Q1a Maximum Marks: 5
        Explain Peer-to-Peer network architecture.
        Model Answer: Peer-to-peer (P2P) architecture is a distributed application architecture that partitions tasks or workloads between peers. Peers are equally privileged, equipotent code participants in the application.

        Q1b Maximum Marks: 5
        What are system attacks?
        Model Answer: System attacks include denial of service, malware, unauthorized access, and eavesdropping.

        Q2a Maximum Marks: 5
        Describe client server architecture.
        Model Answer: Client-server architecture is a computer network architecture in which one centralized computer or server serves client nodes.
        """
        questions = parse_model_questions(sample_model_text)
        self.assertEqual(len(questions), 3)
        self.assertEqual(questions[0]["q_num"], "1a")
        self.assertEqual(questions[0]["max_marks"], 5.0)
        self.assertEqual(questions[0]["difficulty"], "Medium")
        self.assertIn("keywords", questions[0])
        self.assertIn("expected_concepts", questions[0])

    def test_student_answer_parsing(self):
        sample_student_text = """
        1.a Peer to peer architecture is a distributed network where peers share workloads.
        
        Q1(b) System attacks are cyber attacks like malware and dos attacks.
        
        2 - A Client server is a central server model.
        """
        valid_q_nums = {"1a", "1b", "2a"}
        student_ans = parse_student_answers(sample_student_text, valid_q_nums)
        self.assertIn("1a", student_ans)
        self.assertIn("1b", student_ans)
        self.assertIn("2a", student_ans)
        self.assertIn("distributed network", student_ans["1a"])

    def test_feedback_generation(self):
        feedback = generate_question_feedback(
            question_text="Explain Peer-to-Peer architecture",
            model_answer="Peer-to-peer architecture is a distributed application architecture.",
            student_answer="Peer to peer is a distributed network architecture.",
            expected_concepts=["distributed application architecture"],
            keywords=["peer-to-peer", "distributed", "architecture"],
            awarded=4.5,
            max_marks=5.0,
            similarity=0.90,
            ocr_quality=0.95
        )
        self.assertIn("reason", feedback)
        self.assertIn("strengths", feedback)
        self.assertTrue(len(feedback["strengths"]) > 0)
        self.assertGreaterEqual(feedback["confidence_score"], 0.8)


if __name__ == "__main__":
    unittest.main()
