"""Run Nutrient doc-split-v1 with ONNX Runtime's CPU provider."""

import argparse
import hashlib
from itertools import groupby
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
from PIL import Image


ROOT = Path(__file__).resolve().parent
MODEL = "nutrientdocs/doc-split-v1"
REVISION = "dccadc69dd4ae69c63f42aa6715f249c6e5e6cf8"
CALIBRATION = (0.516, -0.402, -0.155)


def boundary_marginals(logits, crf):
    transitions = np.array(crf["trans"])
    emission = np.column_stack((np.zeros(len(logits)), logits))
    forward = np.empty_like(emission)
    forward[0] = crf["start"] + emission[0]
    for i in range(1, len(emission)):
        forward[i] = np.logaddexp.reduce(forward[i - 1, :, None] + transitions, axis=0)
        forward[i] += emission[i]

    backward = np.empty_like(emission)
    backward[-1] = crf["end"]
    for i in range(len(emission) - 2, -1, -1):
        next_tags = emission[i + 1] + backward[i + 1]
        backward[i] = np.logaddexp.reduce(transitions + next_tags[None, :], axis=1)

    posterior = forward + backward
    return np.exp(posterior[:, 1] - np.logaddexp.reduce(posterior, axis=1))


def calibrate(probabilities):
    eps = np.finfo(np.float64).eps
    probabilities = np.clip(probabilities, eps, 1 - eps)
    a, b, c = CALIBRATION
    scores = a * np.log(probabilities) + b * np.log1p(-probabilities) + c
    return np.exp(-np.logaddexp(0, -scores))


def page_pixels(path):
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB").resize((512, 512)), dtype=np.float32)
    return ((pixels / 255 - 0.5) / 0.5).transpose(2, 0, 1)


def infer_batch(pages, sessions, tokenizer, crf, chunk_size):
    image_session, text_session, head_session = sessions
    visual_embeddings = []
    # Both towers are page-local. Keep the contextual boundary head and CRF batch-global.
    visual_start = perf_counter()
    for offset in range(0, len(pages), chunk_size):
        current = pages[offset:offset + chunk_size]
        pixels = np.stack([page_pixels(ROOT / page["image"]) for page in current])
        visual_embeddings.append(
            image_session.run(["image_embed"], {"pixel_values": pixels})[0]
        )
    visual = np.concatenate(visual_embeddings)[None]
    visual_seconds = perf_counter() - visual_start

    outcomes = {}
    if text_session is not None:
        multimodal, multimodal_seconds = decode_with_text(
            pages, text_session, head_session, tokenizer, visual, crf, chunk_size
        )
        outcomes["teacher"] = (multimodal, visual_seconds + multimodal_seconds)

    image_only_start = perf_counter()
    text_width = next(inp.shape[-1] for inp in head_session.get_inputs() if inp.name == "v_txt")
    if not isinstance(text_width, int) or text_width < 1:
        raise ValueError("head input v_txt must have a concrete embedding width")
    gated_text = np.zeros((len(pages), text_width), dtype=np.float32)
    gate = np.zeros(len(pages), dtype=np.float32)
    image_only = decode(head_session, visual, gated_text, gate, crf)
    outcomes["teacher_image_only"] = (image_only, visual_seconds + perf_counter() - image_only_start)
    return outcomes, visual_seconds


def decode_with_text(pages, text_session, head_session, tokenizer, visual, crf, chunk_size):
    text_start = perf_counter()
    text_embeddings = []
    page_texts = [page["text"] or "" for page in pages]
    for offset in range(0, len(pages), chunk_size):
        tokens = tokenizer(
            ["query: " + (text or " ") for text in page_texts[offset:offset + chunk_size]],
            padding=True, truncation=True, max_length=512, return_tensors="np",
        )
        text_embeddings.append(
            text_session.run(["text_embed"], {
                "input_ids": tokens["input_ids"].astype(np.int64),
                "attention_mask": tokens["attention_mask"].astype(np.int64),
            })[0]
        )

    gate = np.array([bool(text.strip()) for text in page_texts], dtype=np.float32)
    gated_text = np.concatenate(text_embeddings) * gate[:, None]
    multimodal = decode(head_session, visual, gated_text, gate, crf)
    return multimodal, perf_counter() - text_start


def decode(head_session, visual, text, gate, crf):
    logits = head_session.run(["boundary_logit"], {
        "v_img": visual,
        "v_txt": text[None],
        "gate": gate[None],
        "mask": np.ones((1, len(gate)), dtype=np.float32),
    })[0][0]
    forced_logits = logits.copy()
    forced_logits[0] = 30
    raw_confidence = boundary_marginals(forced_logits, crf)
    calibrated = calibrate(raw_confidence)
    return logits, raw_confidence, calibrated


def boundary_metrics(rows, key):
    predicted = np.array([row[key] for row in rows], dtype=bool)
    actual = np.array([row["start"] for row in rows], dtype=bool)
    tp = int(np.count_nonzero(predicted & actual))
    fp = int(np.count_nonzero(predicted & ~actual))
    fn = int(np.count_nonzero(~predicted & actual))
    tn = int(np.count_nonzero(~predicted & ~actual))
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True,
                        help=f"Snapshot directory for {MODEL}@{REVISION}")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/pilot.jsonl")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--tau", type=float, default=0.5,
                        help="Minimum calibrated boundary confidence")
    parser.add_argument("--chunk-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--cpu", default=platform.processor())
    parser.add_argument("--image-only", action="store_true",
                        help="Run only the image tower and boundary head, without a tokenizer or text tower")
    args = parser.parse_args()
    if not 0 <= args.tau <= 1 or min(args.chunk_size, args.threads) < 1:
        parser.error("tau must be in [0, 1], and chunk size and threads must be positive")

    manifest_bytes = args.manifest.read_bytes()
    records = [json.loads(line) for line in manifest_bytes.splitlines() if line.strip()]
    if not records:
        parser.error("manifest must contain at least one page")
    labeled = all(isinstance(row["start"], bool) for row in records)
    if not labeled and any(row["start"] is not None for row in records):
        parser.error("boundary labels must be all boolean or all null")

    init_start = perf_counter()
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    def load_session(filename):
        return ort.InferenceSession(
            str(args.model_dir / filename),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    image_session = load_session("image_model.onnx")
    head_session = load_session("head.onnx")
    text_session = tokenizer = transformers_version = None
    if not args.image_only:
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import transformers

        text_session = load_session("text_model.onnx")
        tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
        transformers_version = transformers.__version__
    sessions = image_session, text_session, head_session
    crf = json.loads((args.model_dir / "crf.json").read_text())
    init_seconds = perf_counter() - init_start

    conditions = ["teacher_image_only"] if args.image_only else ["teacher", "teacher_image_only"]
    all_predictions = {name: [] for name in conditions}
    all_batch_stats = {name: [] for name in conditions}
    total_visual_seconds = 0.0
    inference_start = perf_counter()
    seen = set()
    for batch, entries in groupby(records, key=lambda row: row["batch"]):
        pages = list(entries)
        if batch in seen or [row["page"] for row in pages] != list(range(1, len(pages) + 1)):
            parser.error(f"batch {batch} must have contiguous pages numbered from 1")
        if labeled and not pages[0]["start"]:
            parser.error(f"batch {batch} must start with a boundary")
        seen.add(batch)
        combined_start = perf_counter()
        outcomes, visual_seconds = infer_batch(pages, sessions, tokenizer, crf, args.chunk_size)
        total_visual_seconds += visual_seconds
        for name, ((logits, raw, calibrated), seconds) in outcomes.items():
            if not np.isfinite([logits, raw, calibrated]).all():
                raise ValueError(f"batch {batch} contains nonfinite model scores")
            current_predictions = []
            for index, (row, logit, p_raw, p_cal) in enumerate(zip(pages, logits, raw, calibrated)):
                current_predictions.append({
                    "batch": batch, "page": row["page"], "start": row["start"],
                    "prediction": bool(index == 0 or p_cal >= args.tau),
                    "boundary_logit": float(logit), "raw_confidence": float(p_raw),
                    "confidence": float(p_cal),
                    "model_card_prediction": bool(index == 0 or p_raw >= 0.5),
                })
            all_predictions[name].extend(current_predictions)
            all_batch_stats[name].append({
                "batch": batch, "pages": len(pages), "seconds": seconds,
                "shared_visual_seconds": visual_seconds,
                "boundary_metrics_excluding_first": (
                    boundary_metrics(current_predictions[1:], "prediction") if labeled else None
                ),
                "exact_match": (
                    all(row["prediction"] == row["start"] for row in current_predictions)
                    if labeled else None
                ),
            })
        print(f"Batch {batch}: {len(pages)} pages in {perf_counter() - combined_start:.2f} s", flush=True)
    combined_seconds = perf_counter() - inference_start

    common = {
        "model": MODEL, "revision": REVISION,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "provider": "CPUExecutionProvider", "cpu": args.cpu,
        "platform": platform.platform(), "python": platform.python_version(),
        "onnxruntime": ort.__version__, "transformers": transformers_version,
        "numpy": np.__version__, "pillow": Image.__version__,
        "intra_op_threads": args.threads, "tower_chunk_size": args.chunk_size,
        "tau": args.tau, "beta_calibration": CALIBRATION,
        "labels_available": labeled,
        "session_and_tokenizer_load_seconds": init_seconds,
        "timing": (
            "Image-only inference includes image loading, preprocessing, image tower, head, and CRF. "
            "Model initialization and report writing are excluded."
            if args.image_only else
            "Both conditions reuse one measured image tower pass. Per-condition inference sums shared "
            "image work and that condition's text tower, head, and CRF as applicable. Model initialization "
            "and report writing are excluded."
        ),
        "shared_visual_seconds": total_visual_seconds,
        "combined_conditions_wall_seconds": combined_seconds,
    }
    args.results.mkdir(parents=True, exist_ok=True)
    for name, predictions in all_predictions.items():
        batch_stats = all_batch_stats[name]
        interior = [row for row in predictions if row["page"] > 1]
        inference_seconds = sum(batch["seconds"] for batch in batch_stats)
        metrics = {
            **common,
            "input": "image_only" if name == "teacher_image_only" else "image_and_text",
            "pages": len(predictions), "batches": len(batch_stats),
            "boundary_metrics_excluding_first": (
                boundary_metrics(interior, "prediction") if labeled else None
            ),
            "boundary_metrics_including_first": (
                boundary_metrics(predictions, "prediction") if labeled else None
            ),
            "model_card_raw_tau_0_5_excluding_first": (
                boundary_metrics(interior, "model_card_prediction") if labeled else None
            ),
            "exact_batches": sum(batch["exact_match"] for batch in batch_stats) if labeled else None,
            "inference_seconds": inference_seconds,
            "inference_ms_per_page": inference_seconds * 1000 / len(predictions),
            "batch_stats": batch_stats,
        }
        with (args.results / f"{name}_predictions.jsonl").open("w") as stream:
            for prediction in predictions:
                stream.write(json.dumps(prediction, allow_nan=False) + "\n")
        (args.results / f"{name}_metrics.json").write_text(
            json.dumps(metrics, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
