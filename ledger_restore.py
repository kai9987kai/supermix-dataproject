"""Paired temporal interventions on synthetic game-point ledgers."""
from collections import defaultdict
import gzip
import json
from random import Random

from ledger_reconciliation import ACCOUNTS, ROOT, REQUEST, mirror, oracle, pack, scenario_key, solve

GROUPS = {"train": 900, "validation": 150, "test": 150}


def scenario(rng, extended):
    cutoff = rng.randint(24, 40)
    minimum = rng.randint(-10, 45)
    ids = iter(rng.sample(range(100, 999), 16 if extended else 8))
    entries, revisions, interventions = [], [], []
    directions = [1, -1]
    rng.shuffle(directions)
    for account, direction in zip(ACCOUNTS, directions):
        before = minimum - direction * rng.randint(1, 15)
        after = minimum + direction * rng.randint(0 if direction > 0 else 1, 16)
        extras = [rng.randint(-16, 16) for _ in range(5 if extended else 1)]
        def post(points, at):
            entry = f"e{next(ids)}"
            entries.append(dict(id=entry, account=account, points=points, at=at))
            return entry
        post(before - sum(extras), rng.randint(1, 4))
        for amount in extras:
            post(amount, rng.randint(1, cutoff))
        changed = post(after - before, rng.randint(1, 4))
        post(rng.randint(-35, 35), cutoff + rng.randint(1, 4))
        revisions.append(dict(entry=changed, status="void", at=5))
        if extended:
            revisions.extend([dict(entry=changed, status="restore", at=8),
                              dict(entry=changed, status="void", at=13)])
        i = len(revisions)
        revisions.append(dict(entry=changed, status="restore", at=cutoff + rng.randint(1, 4)))
        interventions.append((i, cutoff - rng.randint(0, 3)))
    ordering = list(range(len(revisions)))
    rng.shuffle(ordering)
    edits = dict(interventions)
    late = [revisions[i] for i in ordering]
    early = [dict(revisions[i], at=edits[i]) if i in edits else revisions[i] for i in ordering]
    rng.shuffle(entries)
    return entries, early, late, cutoff, minimum


def generate():
    data, seen = {}, set()
    for k, (split, count) in enumerate(GROUPS.items()):
        rng, rows = Random(361204 + k), []
        for i in range(count):
            extended = split == "test" and i % 2 == 0
            entries, early, late, cutoff, minimum = scenario(rng, extended)
            group = scenario_key(entries, late)
            if group in seen:
                raise ValueError("Repeated scenario")
            seen.add(group)
            cases = [(posts, change, who) for posts in (entries, mirror(entries))
                     for change in (early, late) for who in ACCOUNTS]
            rng.shuffle(cases)
            for j, (posts, change, who) in enumerate(cases):
                x = dict(request=REQUEST, entries=posts, revisions=change,
                         query=dict(account=who, cutoff=cutoff, minimum=minimum))
                rows.append(dict(schema=1, id=f"{group}-{j}", group=group, split=split,
                                 mode="table+text", task="ledger_restore_timing", input=x, target=solve(x),
                                 source=dict(kind="synthetic", license="CC0-1.0",
                                             generator="ledger_restore.py:generate/v1",
                                             cohort="extended" if extended else "standard")))
        rng.shuffle(rows)
        data[split] = rows
    return data


def pair_key(r):
    x = r["input"]
    return (r["group"], pack(x["entries"]), pack(x["query"]))


def scores(rows):
    pairs = defaultdict(list)
    for r in rows:
        x = r["input"]
        stripped = dict(x, revisions=[v for v in x["revisions"] if v["status"] == "void"])
        pairs[pair_key(r)].append(solve(stripped)["meets_minimum"] == r["target"]["meets_minimum"])
    return {"ignore_restores_verdict_accuracy": sum(sum(p) for p in pairs.values()) / len(rows),
            "ignore_restores_pair_accuracy": sum(all(p) for p in pairs.values()) / len(pairs)}


def validate(data):
    if set(data) != set(GROUPS):
        raise ValueError("Unexpected splits")
    counts, seen, ids, inputs = {}, set(), set(), set()
    for split, rows in data.items():
        groups, pairs = defaultdict(list), defaultdict(list)
        for r in rows:
            x, group = r["input"], r["group"]
            cohort = r["source"]["cohort"]
            p = pack(x)
            if (r["split"] != split or group in seen or r["id"] in ids or p in inputs
                    or r["source"]["license"] != "CC0-1.0"
                    or {"standard": (8, 4), "extended": (16, 8)}.get(cohort)
                    != (len(x["entries"]), len(x["revisions"])) or oracle(x) != r["target"]):
                raise ValueError("Invalid row")
            ids.add(r["id"])
            inputs.add(p)
            groups[group].append(r)
            pairs[pair_key(r)].append(r)
        for variants in pairs.values():
            if len(variants) != 2 or len({r["target"]["meets_minimum"] for r in variants}) != 2:
                raise ValueError("Intervention must flip the verdict")
            a, b = [r["input"] for r in variants]
            changed = [(ra, rb) for ra, rb in zip(a["revisions"], b["revisions"]) if ra != rb]
            if (len(changed) != 2 or any(ra["entry"] != rb["entry"]
                    or ra["status"] != "restore" or rb["status"] != "restore"
                    or (ra["at"] <= a["query"]["cutoff"]) == (rb["at"] <= a["query"]["cutoff"])
                    for ra, rb in changed)):
                raise ValueError("Pair changed more than final restoration timing")
        for key, rows_for_group in groups.items():
            if (len(rows_for_group) != 8 or sum(r["target"]["meets_minimum"] for r in rows_for_group) != 4
                    or not any(scenario_key(r["input"]["entries"], r["input"]["revisions"]) == key
                               for r in rows_for_group)):
                raise ValueError("Invalid group")
        seen.update(groups)
        if (len(rows) != 8 * GROUPS[split]
                or sum(r["source"]["cohort"] == "extended" for r in rows) != (600 if split == "test" else 0)
                or scores(rows) != {"ignore_restores_verdict_accuracy": .5, "ignore_restores_pair_accuracy": 0}):
            raise ValueError("Unexpected split counts or shortcut result")
        counts[split] = len(rows)
    return counts


def build():
    data = generate()
    counts = validate(data)
    out = ROOT / "data" / "ledger_restore"
    out.mkdir(parents=True, exist_ok=True)
    for split, rows in data.items():
        raw = ("\n".join(map(pack, rows)) + "\n").encode()
        (out / f"{split}.jsonl.gz").write_bytes(gzip.compress(raw, mtime=0))
    (out / "baseline.json").write_text(json.dumps({s: scores(rs) for s, rs in data.items()}, indent=2) + "\n",
                                        encoding="utf-8")
    return counts


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True))
