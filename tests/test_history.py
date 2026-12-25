import json
import os
import tempfile
import unittest

from quizradar.history import export_markdown, load_history, summarize_history


class TestHistory(unittest.TestCase):
    def test_load_and_summarize(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "hist.jsonl")
            rows = [
                {"question": "Q1?", "answer": "A1", "backend": "ollama", "cached": False},
                {"question": "Q2?", "answer": "A2", "backend": "gguf", "cached": True},
            ]
            with open(path, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            items = load_history(path)
            self.assertEqual(len(items), 2)
            s = summarize_history(items)
            self.assertEqual(s["total"], 2)
            self.assertEqual(s["cached"], 1)

    def test_export_markdown(self):
        md = export_markdown([{"question": "What?", "answer": "This.", "backend": "ollama", "model": "tinyllama"}])
        self.assertIn("# QuizRadar - Historique", md)
        self.assertIn("What?", md)
        self.assertIn("This.", md)


if __name__ == "__main__":
    unittest.main()
