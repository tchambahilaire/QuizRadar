import unittest

from quizradar.llm import build_prompt, validate_mcq_answer
from quizradar.ocr import parse_mcq


class TestLLM(unittest.TestCase):
    def test_build_prompt_mcq_only(self):
        q = "What is 2+2? A) 3 B) 4 C) 5"
        p = build_prompt(q, mode="mcq-only", answer_lang="fr")
        self.assertIn("uniquement par la lettre", p.lower())
        self.assertIn("A. 3", p)

    def test_build_prompt_custom_template(self):
        p = build_prompt("Q?", mode="short", answer_lang="en", custom_template="BODY={body} LANG={lang}")
        self.assertIn("BODY=Question:", p)
        self.assertIn("LANG=en", p)

    def test_validate_mcq_answer_prefix(self):
        parsed = parse_mcq("2+2? A) 3 B) 4")
        self.assertEqual(validate_mcq_answer("B", parsed).strip(), "B")
        self.assertTrue(validate_mcq_answer("The answer is B because 2+2=4", parsed).startswith("B"))


if __name__ == "__main__":
    unittest.main()
