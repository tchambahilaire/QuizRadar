import unittest

from quizradar.ocr import extract_words_with_confidence, postprocess_text, parse_mcq, is_mcq


class TestOCRExtra(unittest.TestCase):
    def test_postprocess_text(self):
        self.assertEqual(postprocess_text("Hello  world ?"), "Hello world?")
        self.assertEqual(postprocess_text("A )  test"), "A) test")

    def test_extract_words_with_confidence(self):
        data = {
            "text": ["What", "is", "2+2", "?" , "noise"],
            "conf": ["90", "88", "92", "95", "10"],
            "left": [1,2,3,4,5],
            "top": [1,1,1,1,1],
            "width": [10,10,10,10,10],
            "height": [10,10,10,10,10],
        }
        text, boxes, conf = extract_words_with_confidence(data, 60)
        self.assertIn("What is 2+2 ?", text)
        self.assertEqual(len(boxes), 4)
        self.assertTrue(conf > 80)

    def test_parse_mcq_numeric(self):
        parsed = parse_mcq("2+2? 1) 3 2) 4 3) 5")
        self.assertIsNotNone(parsed)
        self.assertEqual([o['key'] for o in parsed['options']], ['A','B','C'])

    def test_parse_mcq_true_false(self):
        parsed = parse_mcq("La terre est plate. Vrai Faux")
        self.assertIsNotNone(parsed)
        self.assertEqual([o['text'] for o in parsed['options']], ['Vrai','Faux'])


if __name__ == "__main__":
    unittest.main()
