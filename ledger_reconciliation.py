"""Balanced synthetic as-of reconciliation of revised game-point ledgers."""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parent
SIZES = {"train": 1500, "validation": 250, "test": 250}
ACCOUNTS = ("amber", "teal")
DELTAS = tuple(n for n in range(-12, 21) if n)
OTHER = dict(zip(ACCOUNTS, reversed(ACCOUNTS)))
REQUEST = (
    "At the cutoff (inclusive), sum the points posted to the requested account. "
    "Each entry starts active. Its latest revision by time at or before the cutoff "
    "controls its status: void excludes the entry and restore makes it active again. "
    "Ignore future entries and revisions. Rows can appear in any order. "
    "Report the balance and whether it meets the minimum."
)


def pack(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def solve(x):
    q = x["query"]
    active = {e["id"]: e["points"] for e in x["entries"]
              if e["account"] == q["account"] and e["at"] <= q["cutoff"]}
    kept = active.copy()
    for revision in sorted(x["revisions"], key=lambda r: r["at"]):
        key = revision["entry"]
        if revision["at"] > q["cutoff"] or key not in active:
            continue
        if revision["status"] == "void":
            kept.pop(key, None)
        else:
            kept[key] = active[key]
    balance = sum(kept.values())
    return {"balance": balance, "meets_minimum": balance >= q["minimum"]}


def mirror(entries):
    return [dict(e, account=OTHER[e["account"]]) for e in entries]


def scenario_key(entries, revisions):
    variants = [sorted(e, key=lambda row: row["id"]) for e in (entries, mirror(entries))]
    raw = min(pack(e) for e in variants) + pack(sorted(revisions, key=pack))
    return hashlib.sha256(raw.encode()).hexdigest()


def scenario(rng, long):
    cutoff = rng.randint(24, 28)
    limit = rng.randint(10, 36)
    entries, revisions = [], []
    ids = iter(rng.sample(range(100, 999), 14 if long else 6))
    for account in ACCOUNTS:
        owned = []
        for j in range(7 if long else 3):
            e = {"id": f"e{next(ids)}", "account": account,
                 "points": rng.randint(14, 38) if j == 0 else rng.choice(DELTAS),
                 "at": rng.randint(1, 4) if j < 2 else
                       (cutoff + rng.randint(1, 5) if j == 2 else rng.randint(1, cutoff))}
            owned.append(e)
        entries.extend(owned)
        amended = owned[rng.randrange(2)]["id"]
        revisions.append({"entry": amended, "status": "void", "at": rng.randint(6, 8)})
        if long:
            revisions.extend([{"entry": amended, "status": "restore", "at": rng.randint(9, 13)},
                              {"entry": amended, "status": "void", "at": rng.randint(14, 20)}])
        restored_at = (cutoff + rng.randint(1, 6) if rng.randrange(2)
                       else rng.randint(21 if long else 9, cutoff))
        revisions.append({"entry": amended, "status": "restore", "at": restored_at})
    rng.shuffle(entries)
    rng.shuffle(revisions)
    return entries, revisions, cutoff, limit


def generate():
    pools, seen = {}, set()
    for idx, (split, n) in enumerate(SIZES.items()):
        rng = Random(261203 + idx)
        out = []
        for i in range(n):
            long = split == "test" and i % 2 == 0
            for _ in range(1000):
                entries, revisions, cutoff, limit = scenario(rng, long)
                common = {"request": REQUEST, "revisions": revisions}
                queries = [{"account": a, "cutoff": cutoff, "minimum": limit} for a in ACCOUNTS]
                k = scenario_key(entries, revisions)
                if k not in seen and len({solve(dict(common, entries=entries, query=q))["meets_minimum"]
                                           for q in queries}) == 2:
                    break
            else:
                raise RuntimeError("Could not sample a balanced scenario")
            seen.add(k)
            combinations = [(e, q) for e in (entries, mirror(entries)) for q in queries]
            rng.shuffle(combinations)
            for j, (e, q) in enumerate(combinations):
                x = dict(common, entries=e, query=q)
                out.append({"schema": 1, "id": f"{k}-{j}", "group": k, "split": split,
                            "mode": "table+text", "task": "as_of_ledger_reconciliation",
                            "input": x, "target": solve(x),
                            "source": {"kind": "synthetic", "license": "CC0-1.0",
                                       "generator": "ledger_reconciliation.py:generate/v1",
                                       "cohort": "extended" if long else "standard"}})
        rng.shuffle(out)
        pools[split] = out
    return pools


def ceiling(rows, field):
    buckets = defaultdict(Counter)
    for r in rows:
        x = r["input"]
        ledger = [x["entries"], x["revisions"]]
        view = {"ledger": ledger, "query": x["query"],
                "ledger_and_threshold": [ledger, x["query"]["cutoff"], x["query"]["minimum"]]}[field]
        buckets[pack(view)][r["target"]["meets_minimum"]] += 1
    return sum(max(c.values()) for c in buckets.values()) / len(rows)


def oracle(x):
    """Independent check via per-entry latest eligible revision."""
    q = x["query"]
    balance = 0
    for e in x["entries"]:
        if e["account"] != q["account"] or e["at"] > q["cutoff"]:
            continue
        current = max((r for r in x["revisions"] if r["entry"] == e["id"] and r["at"] <= q["cutoff"]),
                      key=lambda r: r["at"], default={"status": "restore"})
        balance += e["points"] if current["status"] == "restore" else 0
    return {"balance": balance, "meets_minimum": balance >= q["minimum"]}


def validate(splits):
    if set(splits) != set(SIZES):
        raise ValueError("Invalid splits")
    seen, ids, inputs, counts = set(), set(), set(), {}
    for split, rows in splits.items():
        groups = defaultdict(list)
        for row in rows:
            x, group = row["input"], row["group"]
            key = pack(x)
            cohort = row["source"]["cohort"]
            wanted = {"extended": (14, 8), "standard": (6, 4)}.get(cohort)
            if (row["split"] != split or row["id"] in ids or key in inputs or group in seen
                    or group != scenario_key(x["entries"], x["revisions"])
                    or wanted != (len(x["entries"]), len(x["revisions"]))
                    or row["source"]["license"] != "CC0-1.0" or oracle(x) != row["target"]):
                raise ValueError("Invalid row or label")
            ids.add(row["id"])
            inputs.add(key)
            groups[group].append(row)
        for group in groups.values():
            xs = [r["input"] for r in group]
            base = xs[0]
            views = {(pack(x["entries"]), x["query"]["account"]) for x in xs}
            if (len(xs) != 4 or views != {(pack(p), a) for p in (base["entries"], mirror(base["entries"])) for a in ACCOUNTS}
                    or any(x["revisions"] != base["revisions"] or any(x["query"][f] != base["query"][f]
                           for f in ("cutoff", "minimum")) for x in xs)):
                raise ValueError("Incomplete counterfactual group")
        seen.update(groups)
        controls = ("ledger", "query", "ledger_and_threshold")
        if (len(rows) != SIZES[split] * 4
                or sum(r["source"]["cohort"] == "extended" for r in rows) != (500 if split == "test" else 0)
                or any(ceiling(rows, field) != .5 for field in controls)):
            raise ValueError("Invalid cohort sizes or shortcut controls")
        counts[split] = len(rows)
    return counts


def build():
    splits = generate()
    counts = validate(splits)
    dest = ROOT / "data" / "ledger_reconciliation"
    dest.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        (dest / f"{split}.jsonl.gz").write_bytes(gzip.compress(("\n".join(map(pack, rows)) + "\n").encode(), mtime=0))
    controls = {s: {f: ceiling(rows, f) for f in ("ledger", "query", "ledger_and_threshold")}
                for s, rows in splits.items()}
    (dest / "baseline.json").write_text(json.dumps(controls, indent=2) + "\n", encoding="utf-8")
    return counts


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True))
