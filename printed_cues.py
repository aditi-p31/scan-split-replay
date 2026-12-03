"""Exploratory no-fit baseline using printed pagination and leading document IDs."""
import argparse
import json
import re
from pathlib import Path


IDENTIFIER = re.compile(r"(?<![\w-])[a-z]{1,8}[-/]\d+(?:[-/]\d+)*(?![\w-])", re.I)
PAGE_ONE = re.compile(r"\b(?:page|seite|pagina|página|bladzijde)\s*[:.]?\s*1\s*(?:of|von|van|de|sur|/)\s*\d+\b", re.I)


def run(manifest, output):
    last_key = None
    with output.open("w") as writer:
        for line in manifest.read_bytes().splitlines():
            row = json.loads(line)
            lines = [line.strip() for line in row["text"].splitlines() if line.strip()]
            key_match = IDENTIFIER.search(" ".join(lines[:6]))
            key = key_match.group().lower() if key_match else None
            first = row["page"] == 1
            if first:
                last_key = None
            page_one = bool(PAGE_ONE.search(" ".join(lines[:5] + lines[-5:])))
            changed = bool(key and last_key and key != last_key)
            writer.write(json.dumps(dict(batch=row["batch"], page=row["page"],
                                         pred=first or page_one or changed)) + "\n")
            if lines:
                last_key = key


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.manifest, args.output)
