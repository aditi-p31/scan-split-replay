"""Exploratory union of an existing split detector and positive printed cues."""

import argparse
import json
from pathlib import Path

from score import json_lines


def decisions(path):
    result = {}
    for row in json_lines(path):
        key = row["batch"], row["page"]
        value = row.get("pred", row.get("prediction"))
        if key in result or type(value) is not bool:
            raise ValueError(f"Invalid prediction in {path}")
        result[key] = value
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("cues", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model, cues = decisions(args.model), decisions(args.cues)
    if not model or model.keys() != cues.keys():
        parser.error("Predictions must cover the same nonempty set of pages")
    with args.output.open("w") as stream:
        for (batch, page), decision in model.items():
            stream.write(json.dumps(dict(batch=batch, page=page,
                                        pred=decision or cues[batch, page])) + "\n")
