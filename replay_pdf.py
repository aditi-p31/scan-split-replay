"""Offline replay for operators who have a PDF and confirmed page starts."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from combine_predictions import decisions
from pagination_control import control
from score import json_lines, score


class ReplayError(RuntimeError):
    """Failure message that is safe to show without exposing local inputs."""


def stage_pdf(pdf_path, starts, folder, batch, ocr_languages=None, *, model_images=True):
    import pypdfium2 as pdfium

    with pdfium.PdfDocument(pdf_path) as document:
        n = len(document)
        if (not n or not isinstance(starts, list) or not starts or any(type(i) is not int for i in starts)
                or sorted(set(starts)) != starts or starts[0] != 1 or starts[-1] > n):
            raise ReplayError("Each PDF needs ordered, unique, one-based starts including page 1.")
        start_set = set(starts)
        for number in range(1, n + 1):
            page = document[number - 1]
            try:
                text_page = page.get_textpage()
                try:
                    text = text_page.get_text_bounded()
                finally:
                    text_page.close()
                path = None
                if model_images:
                    scale = 768 / max(page.get_size())
                    bitmap = page.render(scale=scale)
                    try:
                        path = str(folder / f"{batch}-{number}.png")
                        bitmap.to_pil().save(path)
                    finally:
                        bitmap.close()
                if ocr_languages and not text.strip():
                    image = page.render(scale=2.5)
                    try:
                        ocr_path = folder / "ocr-input.png"
                        image.to_pil().save(ocr_path)
                    finally:
                        image.close()
                    text = subprocess.run(
                        ["tesseract", str(ocr_path), "stdout", "-l", ocr_languages],
                        check=True, capture_output=True, text=True,
                    ).stdout
            finally:
                page.close()
            yield dict(batch=batch, page=number, image=path, text=text,
                       start=number in start_set, source="operator")


def run_predictor(command, env, name):
    try:
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    except (OSError, subprocess.CalledProcessError):
        raise ReplayError(f"{name} failed. Check the local model files and Python dependencies.") from None


def replay(args):
    jobs = json.loads(args.jobs.read_text(encoding="utf-8"))
    if not isinstance(jobs, list) or not jobs:
        raise ReplayError("The jobs file must contain at least one batch.")
    with TemporaryDirectory(prefix="split-replay-") as work:
        folder = Path(work)
        manifest = folder / "pages.jsonl"
        started = perf_counter()
        with manifest.open("w") as pages:
            for index, job in enumerate(jobs):
                source = args.jobs.resolve().parent / job["pdf"]
                for row in stage_pdf(source, job["starts"], folder, str(index), args.ocr_languages,
                                     model_images=not args.rules_only):
                    pages.write(json.dumps(row) + "\n")
        preparation_seconds = perf_counter() - started
        rows = json_lines(manifest)
        pages_with_text = sum(bool(row["text"].strip()) for row in rows)
        inputs = []
        rule_variants = [("printed-cues", {})] if pages_with_text or not args.rules_only else []
        if not args.rules_only:
            env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                       HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1", PYTHONDONTWRITEBYTECODE="1")
            cmd = [sys.executable, str(Path(__file__).with_name("teacher.py")),
                   "--image-only", "--manifest", str(manifest),
                   "--model-dir", str(args.model_dir), "--results", work,
                   "--threads", str(args.threads)]
            run_predictor(cmd, env, "Nutrient image inference")
            model_path = folder / "teacher_image_only_predictions.jsonl"
            inputs.append(("nutrient-image", model_path))
            if args.tobacco_weights:
                target = folder / "tobacco.jsonl"
                run_predictor([args.tobacco_python, str(Path(__file__).with_name("tobacco_run.py")),
                               "--weights", str(args.tobacco_weights), "--manifest", str(manifest),
                               "--output", str(target), "--threads", str(args.threads)],
                              env, "Tobacco800 image inference")
                inputs.append(("tobacco800-image", target))
            rule_variants.append(("printed-cues-and-image", decisions(model_path)))
        for name, fallback in rule_variants:
            target = folder / (name + ".jsonl")
            target.write_text("".join(json.dumps(r) + "\n" for r in control(rows, fallback)))
            inputs.append((name, target))
        _, totals = score(rows, inputs)
        fields = ("model", "pages", "batches", "docs", "starts", "fp", "fn",
                  "exact_batches", "exact_docs", "edits_per_100_pages")
        summary = [{k: r[k] for k in fields} for r in totals if r["source"] == "all"]
        report = dict(results=summary, pages_with_text=pages_with_text,
                      preparation_including_ocr_seconds=round(preparation_seconds, 2),
                      total_seconds=round(perf_counter()-started, 2))
        if args.rules_only and not pages_with_text:
            message = ("Printed cues unavailable: no page text found."
                       if args.ocr_languages else
                       "Printed cues unavailable: no embedded page text. Use --ocr-languages with local Tesseract.")
            report["rules_unavailable_reason"] = message
            print(message, file=sys.stderr)
        print(json.dumps(report, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", type=Path, help='Local JSON list of {"pdf": "batch.pdf", "starts": [1,4]}')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rules-only", action="store_true", help="Compare printed cues without any image models")
    mode.add_argument("--model-dir", type=Path, help="Local model files for the Nutrient image comparison")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--ocr-languages", help="Run an installed local Tesseract on textless pages, e.g. eng+deu")
    parser.add_argument("--tobacco-weights", type=Path, help="Also compare the published Tobacco800 image checkpoint")
    parser.add_argument("--tobacco-python", default=sys.executable,
                        help="Python environment with TurboPSS local multimodal dependencies")
    args = parser.parse_args()
    if args.rules_only and args.tobacco_weights:
        parser.error("--tobacco-weights requires --model-dir")
    if args.threads < 1:
        parser.error("threads must be positive")
    try:
        return replay(args)
    except ReplayError as error:
        print(error, file=sys.stderr)
    except KeyboardInterrupt:
        print("Replay interrupted.", file=sys.stderr)
        return 130
    except ImportError:
        print("Missing a local PDF replay dependency. See the installation commands in the operator guide.", file=sys.stderr)
    except subprocess.CalledProcessError:
        print("Tesseract failed. Check its installation and selected local languages.", file=sys.stderr)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        print("Replay failed. Check the local jobs JSON, PDF files, and optional OCR setup.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
