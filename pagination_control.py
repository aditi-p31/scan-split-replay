"""Local control with priority for coherent printed pagination and repeated IDs."""

import argparse
import json
import re
from pathlib import Path

from combine_predictions import decisions
from printed_cues import IDENTIFIER
from score import json_lines


COUNTER = re.compile(r"\b(?:page|seite|pagina|página|bladzijde)\s*[:.]?\s*(\d{1,3})\s*(?:of|von|van|de|sur|/)\s*(\d{1,3})\b", re.I)


def control(rows, fallback):
    last_key = last_counter = None
    for row in rows:
        if row["page"] == 1:
            last_key = last_counter = None
        lines = [line.strip() for line in row["text"].splitlines() if line.strip()]
        key_match = IDENTIFIER.search(" ".join(lines[:6]))
        key = key_match.group().lower() if key_match else None
        # Multiple conflicting printed page numbers may be body references or enclosures.
        counters = {(int(i), int(n)) for i, n in COUNTER.findall(row["text"]) if 1 <= int(i) <= int(n)}
        counter = next(iter(counters)) if len(counters) == 1 else None
        page = row["batch"], row["page"]
        if row["page"] == 1 or (counter and counter[0] == 1):
            pred = True
        elif counter and last_counter and counter == (last_counter[0] + 1, last_counter[1]):
            pred = False
        elif key and last_key:
            pred = key != last_key
        else:
            pred = fallback.get(page, False)
        if lines:
            last_counter, last_key = counter, key
        yield dict(batch=row["batch"], page=row["page"], pred=bool(pred))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fallback", type=Path, help="Existing image model decisions for pages without reliable printed evidence")
    args = parser.parse_args()
    rows = json_lines(args.manifest)
    fallback = decisions(args.fallback) if args.fallback else {}
    if args.fallback and set(fallback) != {(r["batch"], r["page"]) for r in rows}:
        parser.error("Fallback predictions must match every page in the manifest")
    with args.output.open("w") as sink:
        for row in control(rows, fallback):
            sink.write(json.dumps(row) + "\n")
