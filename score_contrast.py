"""Score hard-pair predictions without running any model or network requests."""
from collections import defaultdict
from pathlib import Path
import argparse
import json

def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",",":"), allow_nan=False)

def score(rows, predictions):
    truth = {row["id"]:row for row in rows}
    if not truth or len(truth)!=len(rows):
        raise ValueError("Expected nonempty, unique dataset records")
    predicted = {}
    for item in predictions:
        key = item["id"]
        if key not in truth:
            raise ValueError(f"Unknown prediction ID: {key}")
        if key in predicted:
            raise ValueError(f"Duplicate prediction ID: {key}")
        predicted[key] = canonical(item["prediction"])
    pairs = defaultdict(list)
    rows_correct = 0
    for key,row in truth.items():
        correct = predicted.get(key) == canonical(row["target"])
        rows_correct += correct
        pairs[row["pair"]["id"]].append((row["task"],correct))

    tasks = {}
    for members in pairs.values():
        if len(members)!=2 or members[0][0]!=members[1][0]:
            raise ValueError("Expected two records per pair, with the same task")
        stats = tasks.setdefault(members[0][0], {"pairs":0,"pairs_correct":0})
        stats["pairs"] += 1
        stats["pairs_correct"] += all(correct for _,correct in members)
    passed = sum(stats["pairs_correct"] for stats in tasks.values())
    return {"rows":len(rows),"rows_correct":rows_correct,"row_accuracy":rows_correct/len(rows),
            "pairs":len(pairs),"pairs_correct":passed,"pair_accuracy":passed/len(pairs),
            "missing":len(rows)-len(predicted),"by_task":tasks}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions",type=Path,help="JSONL with id and prediction per row")
    parser.add_argument("--split",choices=("validation","test"),default="test")
    args=parser.parse_args()
    base=Path(__file__).resolve().parent/"data"/"contrast"
    print(json.dumps(score(read_rows(base/f"{args.split}.jsonl"),read_rows(args.predictions)),indent=2,sort_keys=True))

if __name__=="__main__":
    main()
