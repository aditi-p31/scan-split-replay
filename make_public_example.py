"""Assemble one known six-page batch from four public IRS sample notices."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import pypdfium2 as pdfium


NOTICES = (
    ("cp142_english.pdf", "02a741b47764061ed1110dc713ca113dd5e6856ce1fcfa870272584826ed8a84"),
    ("cp143_english.pdf", "974a9d5435096def7b98ae82d34a1d94efefd795bbd87e85bef41dc5c7d57404"),
    ("cp145_english.pdf", "83a4f83552123d4bd36d009a336422ce643cf00ff4610e902899d2346a356fe1"),
    ("cp147_english.pdf", "c4f14b128d27c7806fdb5a8ddd6d905a7c2b2d73f16617f85c2b829567aa204b"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the example PDF and reference starts")
    parser.add_argument("--source-dir", type=Path, help="Read the four original PDFs locally instead of downloading them")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    starts = []
    with TemporaryDirectory(dir=args.output.parent) as temp:
        staging = Path(temp) / "example"
        staging.mkdir()
        with pdfium.PdfDocument.new() as merged:
            for name, digest in NOTICES:
                if args.source_dir:
                    data = (args.source_dir / name).read_bytes()
                else:
                    with urlopen(f"https://www.irs.gov/pub/notices/{name}", timeout=30) as response:
                        data = response.read()
                if hashlib.sha256(data).hexdigest() != digest:
                    parser.error(f"The contents of {name} have changed from the measured example.")
                with pdfium.PdfDocument(data) as source:
                    starts.append(len(merged) + 1)
                    merged.import_pages(source)
            if len(merged) != 6 or starts != [1, 3, 4, 6]:
                raise ValueError("Unexpected number or order of notice pages")
            merged.save(staging / "notices.pdf")
        jobs = [{"pdf": "notices.pdf", "starts": starts}]
        (staging / "jobs.json").write_text(json.dumps(jobs, indent=2) + "\n")
        staging.rename(args.output)
    print(f"Created {args.output / 'jobs.json'} for four public notices on six pages.")


if __name__ == "__main__":
    main()
