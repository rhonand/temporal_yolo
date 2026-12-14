"""Compare forecasts on identical video, frame and identity triples."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


def load(path):
    rows = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["sequence"], int(row["frame"]), int(row["track_id"]))
            if key in rows:
                raise ValueError(f"Duplicate match {key} in {path}")
            rows[key] = {k: float(row[k]) for k in ("static_px", "forecast_px", "forecast_iou")}
    return rows


def compare(left, right):
    groups = defaultdict(list)
    keys = sorted(left.keys() & right.keys())
    if not keys:
        raise ValueError("No common matched targets")
    for key in keys:
        groups[key[0]].append(key)
    groups["all"] = keys
    results = []
    for seq, entries in groups.items():
        result = dict(sequence=seq, common=len(entries))
        for label, source in [("a", left), ("b", right)]:
            for metric in ("static_px", "forecast_px", "forecast_iou"):
                result[f"{label}_{metric}"] = mean(source[k][metric] for k in entries)
        result["b_minus_a_px"] = result["b_forecast_px"] - result["a_forecast_px"]
        results.append(result)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    a, b = load(args.a), load(args.b)
    results = compare(a, b)
    print(f"A: {len(a)} matches, B: {len(b)} matches")
    for row in results:
        print(row)
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
