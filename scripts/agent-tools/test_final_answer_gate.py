import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from final_answer_gate import correction_message, evaluate, schema_from_example


class FinalAnswerGateTests(unittest.TestCase):
    def setUp(self):
        self.oracle = {"nonce": "abc", "summary": {"count": 3, "total": 125}, "ids": ["a", "b"]}

    def test_schema_is_strict_and_values_are_checked_separately(self):
        self.assertTrue(schema_from_example(self.oracle)["additionalProperties"] is False)
        result = evaluate('{"nonce":"abc","summary":{"count":3,"total":124},"ids":["a","b"]}', self.oracle)
        self.assertTrue(result["schema_valid"])
        self.assertEqual(result["value_accuracy"]["correct_fields"], 3)
        self.assertEqual(result["value_accuracy"]["mismatches"]["/summary/total"],
                         {"expected": 125, "actual": 124})
        self.assertIn("125", correction_message(result))

    def test_type_and_extra_field_errors_are_format_failures(self):
        result = evaluate('{"nonce":"abc","summary":{"count":"3","total":125},"ids":["a","b"],"extra":1}', self.oracle)
        self.assertFalse(result["schema_valid"])
        self.assertFalse(result["format_adherence"])
        self.assertTrue(result["schema_errors"])

    def test_invalid_json_gets_explicit_json_recovery_lesson(self):
        result = evaluate('```json\n{"nonce":\n```', self.oracle)
        self.assertFalse(result["parsed"])
        self.assertIn("without Markdown fences", correction_message(result))

    def test_correct_result_passes_both_gates(self):
        result = evaluate('{"nonce":"abc","summary":{"count":3,"total":125},"ids":["a","b"]}', self.oracle)
        self.assertTrue(result["format_adherence"])
        self.assertEqual(result["value_accuracy"]["correct_fields"], result["value_accuracy"]["total_fields"])


if __name__ == "__main__":
    unittest.main()
