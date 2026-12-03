"""Replay confirmed PaperlessSplit 0.2.0 exports with a local image-only teacher."""

import argparse
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Optional
import warnings

TEACHER = Path(__file__).with_name("teacher.py").resolve()
BATCH_ID = re.compile(r"[0-9a-f]{12}")
ENGINE_FILES = ("image_model.onnx", "head.onnx", "crf.json")


class Unsupported(ValueError):
    """An export could not be mapped safely to the pinned replay contract."""


def require(condition, reason="invalid_state"):
    if not condition:
        raise Unsupported(reason)


def contained_file(directory, *relative):
    """Resolve an exported file without reading anything outside its directory."""
    requested = directory.joinpath(*relative)
    try:
        path = requested.resolve(strict=True)
    except OSError:
        raise Unsupported("missing_file") from None
    require(path == requested and path.is_file(), "unsafe_file")
    return path


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def channel_levels(value):
    return (
        isinstance(value, list) and len(value) == 3
        and all(type(channel) is int and 0 <= channel <= 255 for channel in value)
    )


@dataclass(frozen=True)
class Page:
    id: int
    start: bool
    removed: bool
    reason: str
    excluded: bool
    rotation: int
    crop: Optional[list]
    skew: float
    deskew: bool
    stretch: Optional[list]

    @classmethod
    def from_state(cls, row):
        require(isinstance(row, dict))
        page_id = row.get("id")
        require(type(page_id) is int and page_id >= 1)
        flags = [row.get(key, default) for key, default in (
            ("doc_start", False), ("removed", False), ("excluded", False), ("deskew", True),
        )]
        require(all(type(flag) is bool for flag in flags))
        start, removed, excluded, deskew = flags
        reason = row.get("removed_reason", "")
        require(isinstance(reason, str))
        rotation = row.get("rotation", 0)
        require(type(rotation) is int and rotation in (0, 90, 180, 270))
        crop = row.get("crop")
        if crop is not None:
            require(isinstance(crop, list) and len(crop) == 4 and all(map(number, crop)))
            left, top, right, bottom = crop
            require(0 <= left < right <= 1 and 0 <= top < bottom <= 1)
        skew = row.get("skew", 0)
        require(number(skew))
        contrast = row.get("contrast", "white")
        require(contrast in ("white", "paper", "off"))
        faint = row.get("faint")
        stretch = None
        if faint is not None:
            require(isinstance(faint, dict))
            black, paper, white = (faint.get(key) for key in ("black", "paper", "white"))
            require(type(black) is int and 0 <= black <= 255)
            require(channel_levels(paper) and channel_levels(white))
            if contrast == "white":
                stretch = [float(black), *(float(channel) for channel in white)]
            elif contrast == "paper":
                require(all(channel > 0 for channel in paper))
                stretch = [
                    float(black),
                    *(round(black + (channel - black) * 255.0 / channel, 1) for channel in paper),
                ]
        return cls(page_id, start, removed, reason, excluded, rotation, crop, skew, deskew, stretch)

    def preview_path(self, directory):
        return contained_file(directory, self.preview_kind(), f"{self.id:04d}.jpg")

    def preview_kind(self):
        return "large_raw" if self.skew and not self.deskew else "large"

    def image_settings(self):
        return self.rotation, self.crop, self.skew, self.preview_kind(), self.stretch

    def write_image(self, source, destination, long_edge, Image):
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(source, formats=["JPEG"]) as jpg:
                image = jpg.convert("RGB")
        if self.stretch:
            black, *white = self.stretch
            lookup = []
            for point in white:
                span = max(1e-6, point - black)
                lookup.extend(max(0, min(255, round((v - black) * 255.0 / span))) for v in range(256))
            image = image.point(lookup)
        if self.crop:
            width, height = image.size
            left, top, right, bottom = (
                round(fraction * size) for fraction, size in zip(self.crop, (width, height, width, height))
            )
            if right > left and bottom > top:
                image = image.crop((left, top, right, bottom))
        if self.rotation:
            image = image.rotate(-self.rotation, expand=True)
        image.thumbnail((long_edge, long_edge), Image.Resampling.LANCZOS)
        image.save(destination, "JPEG", quality=75, optimize=True)


def stored_boundaries(state, pages):
    """Accept only complete original-order full analysis on the same page inputs."""
    if state.get("sort") is not None or "sort" not in state:
        raise Unsupported("sort_history_or_unknown")
    ai = state.get("ai")
    require(isinstance(ai, dict) and ai.get("finished") is True and ai.get("error") == "",
            "analysis_not_successful")
    source_pages = state.get("source_pages")
    require(isinstance(source_pages, list) and source_pages
            and all(type(n) is int and n > 0 for n in source_pages)
            and sum(source_pages) == len(pages), "original_batch_not_complete")
    require([page.id for page in pages] == list(range(1, len(pages) + 1)),
            "page_order_changed")
    raw = state.get("suggestion")
    require(isinstance(raw, list) and len(raw) == len(pages), "suggestion_missing_or_partial")
    try:
        proposed = [Page.from_state(row) for row in raw]
    except (Unsupported, OverflowError) as exc:
        raise Unsupported("invalid_suggestion") from exc
    require([page.id for page in proposed] == [page.id for page in pages], "page_order_changed")
    require(not any(page.excluded for page in pages + proposed), "removal_or_exclusion")
    for original, reviewed in zip(proposed, pages):
        require(original.removed == reviewed.removed, "removal_or_exclusion")
        if original.removed:
            require(original.reason == reviewed.reason, "removal_or_exclusion")
            require(original.reason != "separator", "separator_context")
            require(original.reason == "blank", "removal_or_exclusion")
    require(all(a.image_settings() == b.image_settings() for a, b in zip(pages, proposed)),
            "page_geometry_or_contrast_changed")
    require(proposed[0].start, "suggestion_missing_or_partial")
    retained = [row for row, page in zip(raw, proposed) if not page.removed]
    for row in retained[1:]:
        hint = row.get("ai")
        require(isinstance(hint, dict) and hint.get("confidence") in ("high", "medium", "low")
                and isinstance(hint.get("reason"), str), "suggestion_missing_or_partial")

    boundaries = []
    pending_start = False
    for page in proposed:
        pending_start = pending_start or page.start
        if not page.removed:
            boundaries.append(pending_start)
            pending_start = False
    return boundaries


def load_batch(directory):
    state_path = contained_file(directory, "state.json")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    require(isinstance(state, dict) and state.get("id") == directory.name)
    require(type(state.get("schema_version")) is int and state["schema_version"] == 1, "unsupported_schema")
    require(state.get("status") == "imported", "unconfirmed")
    raw_pages = state.get("pages")
    require(isinstance(raw_pages, list) and raw_pages)
    pages = [Page.from_state(row) for row in raw_pages]
    require(len({page.id for page in pages}) == len(pages))

    # build_documents groups before deleting pages, so a deleted start can move to the first kept page.
    groups = []
    for page in pages:
        if not groups or page.start:
            groups.append((page.excluded, []))
        if not page.removed:
            groups[-1][1].append(page)
    require(not any(excluded and kept for excluded, kept in groups), "excluded_documents")
    kept_groups = [kept for _, kept in groups if kept]
    documents = state.get("documents")
    require(isinstance(documents, list) and len(documents) == len(kept_groups) and documents, "documents_mismatch")
    for document, group in zip(documents, kept_groups):
        require(isinstance(document, dict), "documents_mismatch")
        expected = {
            "pages": [page.id for page in group],
            "rotations": [page.rotation for page in group],
            "crops": [page.crop for page in group],
            "deskews": [page.skew if page.deskew else 0 for page in group],
            "contrasts": [page.stretch for page in group],
        }
        for key, values in expected.items():
            actual = document.get(key)
            # Older states omitted the optional per-page crop, deskew or contrast arrays.
            if key in ("crops", "deskews", "contrasts") and (actual is None or actual == []):
                default = 0 if key == "deskews" else None
                actual = [default] * len(group)
            require(actual == values, "documents_mismatch")

    starts = {group[0].id for group in kept_groups}
    removals = Counter(
        "blank_pages" if page.reason == "blank" else
        "separator_context_pages" if page.reason == "separator" else "manually_removed_pages"
        for page in pages if page.removed
    )
    candidates = [page for page in pages if not page.removed or page.reason == "separator"]
    return state, pages, candidates, starts, removals


def prepare(root, temporary, long_edge):
    directory = (root / "batches").resolve(strict=True)
    require(directory.is_relative_to(root) and directory.is_dir(), "invalid_export")
    totals = Counter(
        exported_batch_directories=0, prepared_batches=0, candidate_pages=0, retained_pages=0,
        confirmed_documents=0, blank_pages=0, manually_removed_pages=0, separator_context_pages=0,
        no_split_retained_batches=0, single_retained_page_batches=0,
    )
    skipped = Counter()
    manifest = None
    unreadable = (OSError, ValueError, OverflowError)
    if temporary is not None:
        from PIL import Image

        manifest = temporary / "manifest.jsonl"
        unreadable += (Image.DecompressionBombError, Image.DecompressionBombWarning)
    expected = {}
    stored = {}
    baseline_skipped = Counter()
    with (manifest.open("w", encoding="utf-8") if manifest else nullcontext()) as stream:
        for source in sorted(directory.iterdir()):
            if not BATCH_ID.fullmatch(source.name):
                continue
            totals["exported_batch_directories"] += 1
            try:
                batch_dir = source.resolve(strict=True)
                require(batch_dir == source and batch_dir.is_dir(), "unsafe_file")
                state, pages, candidates, starts, removals = load_batch(batch_dir)
                key = f"batch-{len(expected) + 1:05d}"
                if stream is not None:
                    rows = []
                    for position, page in enumerate(candidates, 1):
                        image = temporary / f"{key}-{position}.jpg"
                        page.write_image(page.preview_path(batch_dir), image, long_edge, Image)
                        rows.append({
                            "batch": key, "page": position, "image": str(image), "text": "",
                            "start": None, "source": "local-confirmed-export",
                        })
            except Unsupported as exc:
                skipped[str(exc)] += 1
                continue
            except unreadable:
                skipped["unreadable_export"] += 1
                continue
            if stream is not None:
                # Publish rows only after the complete batch has been prepared.
                stream.writelines(json.dumps(row) + "\n" for row in rows)
            labels = [None if page.removed else page.id in starts for page in candidates]
            expected[key] = labels
            try:
                stored[key] = stored_boundaries(state, pages)
            except Unsupported as exc:
                baseline_skipped[str(exc)] += 1
            totals.update(removals)
            totals["prepared_batches"] += 1
            totals["candidate_pages"] += len(candidates)
            retained = sum(label is not None for label in labels)
            totals["retained_pages"] += retained
            totals["confirmed_documents"] += len(starts)
            totals["no_split_retained_batches"] += len(starts) == 1
            totals["single_retained_page_batches"] += retained == 1
    return manifest, expected, totals, skipped, stored, baseline_skipped


def run_teacher(python, model_dir, manifest, temporary, threshold, threads):
    results = temporary / "results"
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               DO_NOT_TRACK="1", PYTHONDONTWRITEBYTECODE="1")
    command = [
        str(python), str(TEACHER), "--model-dir", str(model_dir), "--manifest", str(manifest),
        "--results", str(results), "--tau", str(threshold), "--threads", str(threads), "--image-only",
    ]
    subprocess.run(command, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return results / "teacher_image_only_predictions.jsonl"


def read_predictions(predictions_path, expected):
    predictions = {key: [] for key in expected}
    with predictions_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["batch"]
            require(key in predictions, "invalid_model_output")
            seen = predictions[key]
            require(row["page"] == len(seen) + 1 and type(row["prediction"]) is bool, "invalid_model_output")
            seen.append(row["prediction"])
    return predictions


def score(predictions, expected):
    counts = Counter(tp=0, fp=0, fn=0, tn=0, exact_retained_batches=0,
                     scored_boundary_positions=0, scored_batches=0)
    for key, labels in expected.items():
        require(len(predictions[key]) == len(labels), "invalid_model_output")
        retained = [
            (actual, guess) for actual, guess in zip(labels, predictions[key]) if actual is not None
        ]
        require(retained and retained[0][0], "invalid_model_output")
        cells = {(True, True): "tp", (False, True): "fp", (True, False): "fn", (False, False): "tn"}
        counts.update(cells[pair] for pair in retained[1:])
        counts["scored_boundary_positions"] += len(retained) - 1
        counts["scored_batches"] += 1
        counts["exact_retained_batches"] += all(a == p for a, p in retained[1:])
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirmed-local-export", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--teacher-python", default=sys.executable)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate-only", action="store_true")
    mode.add_argument("--state-only", action="store_true",
                      help="Score stored suggestions from state.json without reading page images")
    parser.add_argument("--image-px", type=int, default=1000)
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.image_px < 1 or args.threads < 1 or not 0 <= args.tau <= 1:
        parser.error("image size and thread count must be positive, and tau must be in [0, 1]")
    if args.state_only and args.model_dir is not None:
        parser.error("--state-only does not use --model-dir")
    if not (args.validate_only or args.state_only) and (
        args.model_dir is None or not all((args.model_dir / name).is_file() for name in ENGINE_FILES)
    ):
        parser.error("provide the complete, already downloaded local teacher snapshot")

    try:
        root = args.confirmed_local_export.resolve(strict=True)
        with (nullcontext() if args.state_only else TemporaryDirectory(prefix="split-replay-")) as workdir:
            temporary = Path(workdir).resolve() if workdir is not None else None
            manifest, expected, totals, skipped, stored, baseline_skipped = prepare(root, temporary, args.image_px)
            matched = {key: expected[key] for key in stored}
            paired = {
                "eligible_batches": len(matched),
                "ineligible_prepared_batches": sum(baseline_skipped.values()),
                "ineligible_counts": dict(baseline_skipped),
                "replay_image_px": None if args.state_only else args.image_px,
                "stored_suggestion": score(stored, matched) if matched else None,
                "offline_teacher": None,
            }
            if expected and not (args.validate_only or args.state_only):
                results_path = run_teacher(
                    args.teacher_python, args.model_dir.resolve(), manifest, temporary, args.tau, args.threads
                )
                predictions = read_predictions(results_path, expected)
                totals.update(score(predictions, expected))
                if matched:
                    paired["offline_teacher"] = score(predictions, matched)
            report = {**totals, "skipped_batches": sum(skipped.values()),
                      "skip_counts": dict(skipped), "paired_baseline": paired}
            if args.state_only:
                report["state_only"] = True
            print(json.dumps(report, sort_keys=True))
    except KeyboardInterrupt:
        print("Replay interrupted.", file=sys.stderr)
        return 130
    except ImportError:
        print("Image validation and replay require Pillow. See the replay guide for setup.", file=sys.stderr)
        return 2
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError, RuntimeError):
        print("Replay failed. Check the export layout, local model snapshot, and teacher environment.", file=sys.stderr)
        return 2
    return 0 if expected else 2


if __name__ == "__main__":
    sys.exit(main())
