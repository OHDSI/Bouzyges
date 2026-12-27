import unittest

from bouzyges.models import SemanticPortrait


class TestPortraitContext(unittest.TestCase):
    def test_generator_context_survives_multiple_reads(self):
        portrait = SemanticPortrait("t", (c for c in ["a", "b"]))
        self.assertIsInstance(portrait.context, tuple)
        self.assertEqual("; ".join(portrait.context), "a; b")
        self.assertEqual("; ".join(portrait.context), "a; b")

    def test_none_and_empty_stay_falsy(self):
        self.assertIsNone(SemanticPortrait("t").context)
        self.assertFalse(SemanticPortrait("t", []).context)


if __name__ == "__main__":
    unittest.main()
