import contextlib
import copy
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import replay_local


def make_state(batch_id):
    pages = [{"id": page, "doc_start": page in (1, 3)} for page in range(1, 4)]
    suggestion = [
        {"id": 1, "doc_start": True},
        {"id": 2, "doc_start": True, "ai": {"confidence": "high", "reason": "example"}},
        {"id": 3, "doc_start": False, "ai": {"confidence": "low", "reason": "example"}},
    ]
    return {
        "id": batch_id, "schema_version": 1, "status": "imported", "sort": None,
        "source_pages": [3], "ai": {"finished": True, "error": ""},
        "pages": pages, "suggestion": suggestion,
        "documents": [{"pages": [1, 2], "rotations": [0, 0]}, {"pages": [3], "rotations": [0]}],
    }


class ReplayBaselineTest(unittest.TestCase):
    def test_reject_incomplete_or_changed_baselines(self):
        state = make_state("000000000001")
        pages = [replay_local.Page.from_state(row) for row in state["pages"]]
        self.assertEqual(replay_local.stored_boundaries(state, pages), [True, True, False])
        review_variations = [
            ("analysis_not_successful", lambda s: s["ai"].update(finished=False)),
            ("analysis_not_successful", lambda s: s["ai"].update(error={"key": "ai.failed"})),
            ("sort_history_or_unknown", lambda s: s.update(sort={"page_range": [1, 2]})),
            ("sort_history_or_unknown", lambda s: s.pop("sort")),
            ("original_batch_not_complete", lambda s: s.update(source_pages=[5])),
            ("page_order_changed", lambda s: s["suggestion"].reverse()),
            ("suggestion_missing_or_partial", lambda s: s["suggestion"][1].pop("ai")),
            ("removal_or_exclusion",
             lambda s: s["suggestion"][1].update(removed=True, removed_reason="separator")),
            ("page_geometry_or_contrast_changed", lambda s: s["suggestion"][1].update(rotation=90)),
        ]
        for reason, modify in review_variations:
            with self.subTest(reason=reason):
                modified = copy.deepcopy(state)
                modify(modified)
                with self.assertRaisesRegex(replay_local.Unsupported, "^" + reason + "$"):
                    replay_local.stored_boundaries(modified, pages)

    def test_matched_counts_and_validate_only(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            eligible_id, failed_id = "000000000001", "000000000002"
            for batch_id in (eligible_id, failed_id):
                directory = root / "batches" / batch_id
                (directory / "large").mkdir(parents=True)
                state = make_state(batch_id)
                if batch_id == failed_id:
                    state["ai"]["finished"] = False
                (directory / "state.json").write_text(json.dumps(state), encoding="utf-8")
                for page in range(1, 4):
                    Image.new("RGB", (8, 12), "white").save(directory / "large" / f"{page:04d}.jpg")
            model = root / "model"
            model.mkdir()
            for name in replay_local.ENGINE_FILES:
                (model / name).touch()

            def infer(python, model_dir, manifest, temporary, threshold, threads):
                self.assertTrue(model_dir.is_dir())
                jsonl = temporary / "mock.jsonl"
                parsed = [json.loads(line) for line in manifest.read_text().splitlines()]
                for row in parsed:
                    row["prediction"] = row["page"] == 1 or (
                        row["batch"] == "batch-00001" and row["page"] == 3
                    )
                jsonl.write_text("".join(json.dumps(row) + "\n" for row in parsed))
                return jsonl

            base_args = ["replay_local.py", "--confirmed-local-export", str(root)]
            for extra, expected_calls in [(["--validate-only"], 0), (["--model-dir", str(model)], 1)]:
                with patch("sys.argv", base_args + extra), patch.object(
                    replay_local, "run_teacher", side_effect=infer
                ) as run, contextlib.redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(replay_local.main(), 0)
                self.assertEqual(run.call_count, expected_calls)
                self.assertNotIn(eligible_id, output.getvalue())
                self.assertNotIn(failed_id, output.getvalue())
                report = json.loads(output.getvalue())
                pair = report["paired_baseline"]
                self.assertEqual(report["prepared_batches"], 2)
                self.assertEqual(pair["eligible_batches"], 1)
                self.assertEqual(pair["ineligible_counts"], {"analysis_not_successful": 1})
                self.assertEqual(pair["replay_image_px"], 1000)
                self.assertEqual(pair["stored_suggestion"]["fp"], 1)
                self.assertEqual(pair["stored_suggestion"]["fn"], 1)
                if expected_calls:
                    self.assertEqual(report["scored_batches"], 2)
                    self.assertEqual(report["fn"], 1)
                    self.assertEqual(pair["offline_teacher"]["scored_batches"], 1)
                    self.assertEqual(pair["offline_teacher"]["fn"], 0)
                    self.assertEqual(pair["offline_teacher"]["exact_retained_batches"], 1)
                else:
                    self.assertNotIn("scored_batches", report)
                    self.assertIsNone(pair["offline_teacher"])

    def test_unchanged_leading_and_middle_blanks_pair_on_retained_pages(self):
        batch_id = "000000000003"
        state = make_state(batch_id)
        state["source_pages"] = [5]
        state["pages"] = [
            {"id": page, "doc_start": page in (1, 5), "removed": page in (1, 3),
             "removed_reason": "blank" if page in (1, 3) else ""}
            for page in range(1, 6)
        ]
        state["suggestion"] = copy.deepcopy(state["pages"])
        state["suggestion"][3]["doc_start"] = True
        state["suggestion"][4]["doc_start"] = False
        for page in (4, 5):
            state["suggestion"][page - 1]["ai"] = {"confidence": "high", "reason": "example"}
        state["documents"] = [{"pages": [2, 4], "rotations": [0, 0]}, {"pages": [5], "rotations": [0]}]

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            batch = root / "batches" / batch_id
            (batch / "large").mkdir(parents=True)
            work = root / "work"
            work.mkdir()
            (batch / "state.json").write_text(json.dumps(state), encoding="utf-8")
            for page in (2, 4, 5):
                Image.new("RGB", (8, 12), "white").save(batch / "large" / f"{page:04d}.jpg")
            _, expected, totals, _, stored, skipped = replay_local.prepare(root, work, 1000)
            self.assertFalse(skipped)
            self.assertEqual(totals["blank_pages"], 2)
            self.assertEqual(totals["candidate_pages"], 3)
            self.assertEqual(expected, {"batch-00001": [True, False, True]})
            self.assertEqual(stored, {"batch-00001": [True, True, False]})
            counts = replay_local.score(stored, expected)
            self.assertEqual((counts["scored_boundary_positions"], counts["fp"], counts["fn"]),
                             (2, 1, 1))

        pages = [replay_local.Page.from_state(row) for row in state["pages"]]
        state["suggestion"][2].update(removed=False, removed_reason="")
        with self.assertRaisesRegex(replay_local.Unsupported, "^removal_or_exclusion$"):
            replay_local.stored_boundaries(state, pages)
        state["suggestion"][2].update(removed=True, removed_reason="separator")
        state["pages"][2]["removed_reason"] = "separator"
        pages = [replay_local.Page.from_state(row) for row in state["pages"]]
        with self.assertRaisesRegex(replay_local.Unsupported, "^separator_context$"):
            replay_local.stored_boundaries(state, pages)

    def test_state_only_scores_without_previews_or_site_packages(self):
        with tempfile.TemporaryDirectory(prefix="private-export-") as folder:
            root = Path(folder)
            eligible_id, partial_id, pending_id = ("abc000000001", "abc000000002", "abc000000003")
            for batch_id in (eligible_id, partial_id, pending_id):
                batch = root / "batches" / batch_id
                batch.mkdir(parents=True)
                state = make_state(batch_id)
                if batch_id == partial_id:
                    state["suggestion"][1].pop("ai")
                if batch_id == pending_id:
                    state["status"] = "review"
                (batch / "state.json").write_text(json.dumps(state), encoding="utf-8")

            command = [str(Path(replay_local.__file__).resolve()), "--confirmed-local-export", folder]
            completed = subprocess.run([sys.executable, "-I", "-S", *command, "--state-only"],
                                       check=True, text=True, capture_output=True)
            self.assertEqual(completed.stderr, "")
            for private in (folder, eligible_id, partial_id, pending_id, "state.json", "example"):
                self.assertNotIn(private, completed.stdout)
            report = json.loads(completed.stdout)
            self.assertTrue(report["state_only"])
            self.assertEqual(report["prepared_batches"], 2)
            self.assertEqual(report["skip_counts"], {"unconfirmed": 1})
            paired = report["paired_baseline"]
            self.assertEqual(paired["eligible_batches"], 1)
            self.assertEqual(paired["ineligible_counts"], {"suggestion_missing_or_partial": 1})
            self.assertIsNone(paired["replay_image_px"])
            self.assertIsNone(paired["offline_teacher"])

            for batch_id in (eligible_id, partial_id):
                previews = root / "batches" / batch_id / "large"
                previews.mkdir()
                for page in range(1, 4):
                    Image.new("RGB", (8, 12), "white").save(previews / f"{page:04d}.jpg")
            validated = subprocess.run([sys.executable, *command, "--validate-only"],
                                       check=True, text=True, capture_output=True)
            validated_report = json.loads(validated.stdout)
            self.assertNotIn("state_only", validated_report)
            validated_report["state_only"] = True
            validated_report["paired_baseline"]["replay_image_px"] = None
            self.assertEqual(report, validated_report)


if __name__ == "__main__":
    unittest.main()
