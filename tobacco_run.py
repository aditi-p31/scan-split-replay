"""Run the published TurboPSS 0.1.1 Tobacco800 image predictor on page manifests."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import torch
from turbopss.backends.oss.tobacco800_image import HDF5VGG16ImagePredictor


def peak_rss_bytes():
    # getrusage reports bytes on macOS and KiB on Linux. Other platforms may not provide it.
    if sys.platform not in ("darwin", "linux"):
        return None
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == "darwin" else 1024 * rss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument("--manifest", type=Path, default=root / "data/pilot.jsonl")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=root / "results/tobacco_image.jsonl")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    torch.set_num_threads(args.threads)
    started = perf_counter()
    predictor = HDF5VGG16ImagePredictor(args.weights, device="cpu", batch_size=4)
    init_seconds = perf_counter() - started
    rows = [json.loads(line) for line in args.manifest.read_bytes().splitlines()]
    results = []
    for pos in range(0, len(rows), 4):
        group = rows[pos:pos + 4]
        images = [(root / row["image"]).read_bytes() for row in group if row["page"] > 1]
        probabilities = iter(predictor.predict_first_page_probabilities(images) if images else ())
        for row in group:
            score = 1.0 if row["page"] == 1 else next(probabilities)
            results.append(dict(batch=row["batch"], page=row["page"], pred=score >= 0.5, score=score))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row) + "\n" for row in results), encoding="utf-8")
    timing = dict(pages=len(rows), initializer_seconds=init_seconds,
                  inference_seconds=perf_counter() - started - init_seconds,
                  peak_rss_bytes=peak_rss_bytes(),
                  cpu_threads=args.threads, torch_version=torch.__version__)
    args.output.with_suffix(".timing.json").write_text(json.dumps(timing, indent=2) + "\n")
    print(json.dumps(timing))


if __name__ == "__main__":
    main()
