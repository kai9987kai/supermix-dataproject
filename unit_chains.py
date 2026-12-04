"""Exact rational conversion over synthetic catalogs with held-out chain lengths."""
from collections import defaultdict, deque
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from math import prod
from random import Random

from ledger_reconciliation import ROOT, pack

SCENARIOS = {"train": 1500, "validation": 250, "test": 250}
REQUEST = ("Each rule [A,B,n,d] means one A equals n/d B. Rules can be used in "
           "either direction. Convert the requested quantity exactly and return the "
           "reduced numerator, denominator, and ordered unit path. These units are fictional.")


def target(value, path):
    return dict(numerator=value.numerator, denominator=value.denominator, path=path)


def solve(x, max_hops=None):
    graph = defaultdict(list)
    for a, b, n, d in x["rules"]:
        graph[a].append((b, Fraction(n, d)))
        graph[b].append((a, Fraction(d, n)))
    q = x["query"]
    seen = {q["from"]}
    paths = deque([(Fraction(q["amount"]), [q["from"]])])
    while paths:
        value, path = paths.popleft()
        if path[-1] == q["to"]:
            return target(value, path)
        if max_hops is not None and len(path) - 1 >= max_hops:
            continue
        for nxt, ratio in graph[path[-1]]:
            if nxt not in seen:
                seen.add(nxt)
                paths.append((value * ratio, path + [nxt]))
    return None


def pair_key(row):
    return row["group"], pack(row["input"]["query"])


def controls(rows):
    pairs = defaultdict(list)
    for row in rows:
        pairs[pair_key(row)].append(row)
    correct = 0
    for pair in pairs.values():
        frozen = pair[0]["target"]
        correct += sum(item["target"] == frozen for item in pair)
    return {"two_hop_coverage": sum(solve(r["input"], 2) is not None for r in rows) / len(rows),
            "frozen_rate_row_accuracy": correct / len(rows),
            "frozen_rate_pair_accuracy": sum(len(p) == 2 and p[0]["target"] == p[1]["target"]
                                             for p in pairs.values()) / len(pairs)}


def generate():
    splits = {}
    for k, (split, count) in enumerate(SCENARIOS.items()):
        rng, rows = Random(861204 + k), []
        for i in range(count):
            long = split == "test" and i % 2 == 0
            hops = rng.randint(3, 5) if long else rng.randint(1, 2)
            names = [f"u{j}" for j in rng.sample(range(100, 999), hops + 3)]
            path, decoys = names[:hops+1], names[hops+1:]
            pairs = list(zip(path, path[1:])) + [(rng.choice(path), u) for u in decoys]
            # A rule may be written in either orientation. Preserve its forward
            # path multiplier separately for the constructive reference answer.
            directions = [rng.choice([True, False]) for _ in pairs]
            rates = [Fraction(rng.randint(2, 17), rng.randint(2, 17)) for _ in pairs]
            altered = rng.randrange(hops)
            other = rates.copy()
            other[altered] *= rng.choice([2, 3, 5])
            order = list(range(len(pairs)))
            rng.shuffle(order)
            def catalog(factors):
                rules = []
                for j in order:
                    a, b = pairs[j]
                    rate = factors[j]
                    if directions[j]:
                        a, b, rate = b, a, 1 / rate
                    rules.append([a, b, rate.numerator, rate.denominator])
                return rules
            views = [catalog(factors) for factors in (rates, other)]
            group = sha256(pack(sorted([sorted(v) for v in views])).encode()).hexdigest()
            amounts = [rng.randint(1, 39), rng.randint(1, 39)]
            cases = [(v, reverse) for v in range(2) for reverse in (False, True)]
            rng.shuffle(cases)
            for j, (view, reverse) in enumerate(cases):
                length_path = path[::-1] if reverse else path
                amount = amounts[reverse]
                q = {"from":length_path[0], "to":length_path[-1], "amount":amount}
                factor = prod((rates, other)[view][:hops])
                expected = target(amount / factor if reverse else amount * factor, length_path)
                rows.append(dict(schema=1, id=f"{group}-{j}", group=group, split=split,
                                 mode="table+text", task="unit_chain_conversion",
                                 input=dict(request=REQUEST, rules=views[view], query=q), target=expected,
                                 source=dict(kind="synthetic", license="CC0-1.0",
                                             generator="unit_chains.py:generate/v1",
                                             cohort="extended" if long else "standard")))
        rng.shuffle(rows)
        splits[split] = rows
    return splits


def validate(data):
    if set(data) != set(SCENARIOS):
        raise ValueError("Invalid splits")
    counts, seen, ids, inputs = {}, set(), set(), set()
    for split, rows in data.items():
        groups, pairs = defaultdict(list), defaultdict(list)
        for r in rows:
            x, group = r["input"], r["group"]
            n = len(r["target"]["path"]) - 1
            long = r["source"]["cohort"] == "extended"
            p = pack(x)
            if (r["split"] != split or group in seen or r["id"] in ids or p in inputs
                    or r["source"]["license"] != "CC0-1.0"
                    or not (3 <= n <= 5 if long else 1 <= n <= 2)
                    or len(x["rules"]) != n + 2 or solve(x) != r["target"]):
                raise ValueError("Invalid row")
            ids.add(r["id"])
            inputs.add(p)
            groups[group].append(r)
            pairs[pair_key(r)].append(r)
        for a in pairs.values():
            if len(a) != 2 or a[0]["target"] == a[1]["target"]:
                raise ValueError("Missing rate intervention")
            changes = [(x, y) for x, y in zip(a[0]["input"]["rules"], a[1]["input"]["rules"]) if x != y]
            if len(changes) != 1 or changes[0][0][:2] != changes[0][1][:2]:
                raise ValueError("Intervention must change exactly one ratio")
        for group, rs in groups.items():
            canonical = sorted(json.loads(v) for v in {pack(sorted(r["input"]["rules"])) for r in rs})
            queries = {tuple(r["target"]["path"]) for r in rs}
            if (len(rs) != 4 or len(canonical) != 2 or len(queries) != 2
                    or any(q[::-1] not in queries for q in queries)
                    or sha256(pack(canonical).encode()).hexdigest() != group):
                raise ValueError("Invalid catalog family")
        seen.update(groups)
        want = .5 if split == "test" else 1
        if (len(rows) != SCENARIOS[split] * 4
                or controls(rows) != dict(two_hop_coverage=want, frozen_rate_row_accuracy=.5,
                                          frozen_rate_pair_accuracy=0)):
            raise ValueError("Bad split sizes or controls")
        counts[split] = len(rows)
    return counts


def build():
    data = generate()
    counts = validate(data)
    out = ROOT / "data" / "unit_chains"
    out.mkdir(parents=True, exist_ok=True)
    for split, rows in data.items():
        (out / f"{split}.jsonl.gz").write_bytes(gzip.compress(("\n".join(map(pack, rows)) + "\n").encode(), mtime=0))
    (out / "baseline.json").write_text(json.dumps({s: controls(rs) for s, rs in data.items()}, indent=2) + "\n",
                                        encoding="utf-8")
    return counts


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True))
