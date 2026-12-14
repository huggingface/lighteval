import json
import unittest

from lighteval.models.model_output import ModelResponse
from lighteval.tasks.tasks.multi_swe_bench import (
    LANGUAGE_FILES,
    TASKS_TABLE,
    extract_unified_diff,
    multi_swe_bench_prompt,
)
from lighteval.tasks.tasks.multi_swe_bench import MultiSWEBenchResolved


def _row():
    return {
        "org": "zeromicro",
        "repo": "go-zero",
        "number": 2537,
        "base": {"sha": "de5c59aad38eb28eb3328b8845ad61c820b3fbc8", "ref": "master", "label": "zeromicro:master"},
        "resolved_issues": [
            {"number": 2400, "title": "support uuid.UUID in mapping", "body": "A struct field of type uuid.UUID stays zero."}
        ],
        "title": "SECRET_PR_TITLE",
        "body": "SECRET_PR_BODY",
        "hints": "SECRET_HINT",
        "fix_patch": "SECRET_FIX processFieldTextUnmarshaler",
        "test_patch": "SECRET_TEST_PATCH",
    }


class MultiSWEBenchTaskTest(unittest.TestCase):
    def test_languages_are_registered(self):
        names = {task.name for task in TASKS_TABLE}
        self.assertIn("multi_swe_bench", names)
        self.assertEqual({f"multi_swe_bench:{language}" for language in LANGUAGE_FILES} | {"multi_swe_bench"}, names)

    def test_prompt_contains_the_issue_and_hides_the_answer(self):
        doc = multi_swe_bench_prompt(_row(), "multi_swe_bench:go")
        self.assertIn("support uuid.UUID in mapping", doc.query)
        self.assertIn("de5c59aad38eb28eb3328b8845ad61c820b3fbc8", doc.query)
        for secret in ("SECRET_PR_TITLE", "SECRET_PR_BODY", "SECRET_HINT", "SECRET_FIX", "SECRET_TEST_PATCH"):
            self.assertNotIn(secret, doc.query)
        self.assertEqual(doc.specific["instance"]["fix_patch"], _row()["fix_patch"])
        json.dumps(doc.specific["instance"])

    def test_extracts_a_diff_from_fenced_or_raw_text(self):
        raw = "diff --git a/a.go b/a.go\n--- a/a.go\n+++ b/a.go\n@@\n+x\n"
        self.assertEqual(extract_unified_diff(f"Here is the patch:\n```diff\n{raw}```\n"), raw)
        self.assertEqual(extract_unified_diff("no diff here"), "")

    def test_blank_answer_scores_zero_without_docker(self):
        doc = multi_swe_bench_prompt(_row(), "multi_swe_bench:go")
        score = MultiSWEBenchResolved().compute(ModelResponse(text=["I cannot produce a diff."]), doc)
        self.assertEqual(score, 0.0)


if __name__ == "__main__":
    unittest.main()
