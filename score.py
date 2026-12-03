"""Score matched page decisions, excluding compulsory first pages."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def json_lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def spans(starts, length):
    points = sorted(starts) + [length + 1]
    return set(zip(points[:-1], (point - 1 for point in points[1:])))


def score(manifest, inputs, silver=None):
    if silver:
        starts = set(silver["candidate_starts"])
        assert {r["batch"] for r in manifest} == {silver["batch"]}
        assert len(manifest) == silver["pages"]
        manifest = [dict(r, start=r["page"] in starts) for r in manifest]
    truth = {(r["batch"], r["page"]): r for r in manifest}
    if len(truth) != len(manifest):
        raise ValueError("Duplicate reference page")
    groups = defaultdict(list)
    for row in manifest:
        if type(row["start"]) is not bool:
            raise ValueError("Missing reference label")
        groups[row["batch"]].append(row)
    methods = {
        "no internal cuts": {k: k[1] == 1 for k in truth},
        "every page": dict.fromkeys(truth, True),
    }
    for name, path in inputs:
        pred = {}
        for row in json_lines(path):
            key = row["batch"], row["page"]
            value = row.get("pred", row.get("prediction"))
            if key in pred or type(value) is not bool:
                raise ValueError(f"Invalid prediction in {path}: {key}")
            pred[key] = value
        if pred.keys() != truth.keys():
            raise ValueError(f"Unmatched pages in {path}")
        methods[name] = pred
    batch_scores = []
    for name, predictions in methods.items():
        for batch, rows in groups.items():
            n = len(rows)
            if sorted(r["page"] for r in rows) != list(range(1, n + 1)):
                raise ValueError(f"Page index gap in {batch}")
            actual = {r["page"] for r in rows if r["start"]}
            pred = {r["page"] for r in rows if predictions[batch, r["page"]]}
            if 1 not in actual or 1 not in pred:
                raise ValueError("Every batch must start on page one")
            detected = (pred & actual) - {1}
            missed, extra = actual - pred, pred - actual
            ambiguous = set(silver["uncertain_positions"]) if silver else set()
            batch_scores.append(dict(
                model=name, source=rows[0]["source"], batch=batch, pages=n, batches=1,
                exact_batches=int(pred == actual), docs=len(actual),
                exact_docs=len(spans(actual, n) & spans(pred, n)),
                starts=len(actual) - 1, tp=len(detected), fp=len(extra), fn=len(missed),
                edits=len(extra) + len(missed),
                edits_excluding_ambiguous=len((extra | missed) - ambiguous),
            ))
    grouped = defaultdict(list)
    for row in batch_scores:
        grouped[row["model"],row["source"]].append(row)
        grouped[row["model"],"all"].append(row)
    summary = []
    for (model, source), rows in grouped.items():
        totals = {k: sum(r[k] for r in rows) for k in rows[0] if k not in {"source","model","batch"}}
        tp, fp, fn = (totals[k] for k in ("tp","fp","fn"))
        summary.append(dict(model=model, source=source, **totals,
                            f1=round(2*tp/(2*tp+fp+fn), 4) if 2*tp+fp+fn else None,
                            edits_per_100_pages=round(100*totals["edits"]/totals["pages"], 2)))
    return batch_scores, summary


def save(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("methods", nargs="+", help="NAME=predictions.jsonl")
    parser.add_argument("--silver", type=Path)
    args = parser.parse_args()
    inputs = [(name, Path(path)) for name, path in (s.split("=",1) for s in args.methods)]
    per_batch, summary = score(json_lines(args.manifest), inputs,
                               json.loads(args.silver.read_text()) if args.silver else None)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    save(args.output_dir / "by-batch.csv", per_batch)
    save(args.output_dir / "summary.csv", summary)
