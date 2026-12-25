import unittest

from quizradar.ocr import is_mcq, is_question, normalize_text, parse_mcq


class TestOCR(unittest.TestCase):
    def test_normalize_text(self):
        self.assertEqual(normalize_text("  hello   world \n"), "hello world")

    def test_is_question_mark(self):
        self.assertTrue(is_question("What is Python?"))

    def test_is_question_prefix_fr(self):
        self.assertTrue(is_question("Comment fonctionne cette fonction"))

    def test_is_question_false(self):
        self.assertFalse(is_question("Bonjour tout le monde"))

    def test_is_mcq(self):
        text = "What is 2+2? A) 3 B) 4 C) 5 D) 22"
        self.assertTrue(is_mcq(text))

    def test_parse_mcq(self):
        text = "What is 2+2? A) 3 B) 4 C) 5 D) 22"
        parsed = parse_mcq(text)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["question"], "What is 2+2?")
        self.assertEqual([o["key"] for o in parsed["options"]], ["A", "B", "C", "D"])
        self.assertEqual(parsed["options"][1]["text"], "4")

    def test_parse_mcq_none(self):
        self.assertIsNone(parse_mcq("Just some text without options"))


if __name__ == "__main__":
    unittest.main()
