"""Generate three paired synthetic tasks; no external data or executable code."""
from collections import defaultdict
from pathlib import Path
from random import Random
import argparse
import gzip
import hashlib
import json

ROOT = Path(__file__).resolve().parent
SEED = 260315
SIZES = {"train": 1800, "validation": 450, "test": 450}
MODES = {
    "plan_preference": ("preference", "rank_plans"),
    "grounded_lookup": ("retrieval", "cited_lookup_or_abstain"),
    "state_execution": ("execution", "execute_register_program"),
}
REQUESTS = {
    "plan_preference": "Choose the plan with the lowest value for the stated priority.",
    "grounded_lookup": "Return the slot count and cite the matching record ID. If the zone is absent, return null and cite nothing. Match the full zone name.",
    "state_execution": "Run the instruction list in order. add d s adds register s to register d; sub d s subtracts s from d; swap d s exchanges d and s; neg d negates d. Return the final registers.",
}


def dump(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def preferred(options, priority):
    winner = min(range(len(options)), key=lambda i: options[i][priority])
    return {"choice": winner, "chosen": options[winner], "rejected": options[1-winner]}


def answer(zone, records):
    matches = [r for r in records if r["zone"] == zone]
    if not matches:
        return {"answer": None, "evidence": []}
    if len(matches) != 1:
        raise ValueError("Zone is ambiguous")
    return {"answer": matches[0]["slots"], "evidence": [matches[0]["record_id"]]}


def execute(registers, program):
    state = registers.copy()
    for op, dst, *args in program:
        if dst not in range(len(state)):
            raise ValueError("Destination out of range")
        if op == "neg" and not args:
            state[dst] = -state[dst]
            continue
        if len(args) != 1 or args[0] not in range(len(state)) or op not in ("add", "sub", "swap"):
            raise ValueError("Invalid instruction")
        src = args[0]
        if op == "add":
            state[dst] += state[src]
        elif op == "sub":
            state[dst] -= state[src]
        else:
            state[dst], state[src] = state[src], state[dst]
    return state


def preference_pair(rng, extended):
    high = 90 if extended else 45
    fast, slow = sorted(rng.sample(range(1, high), 2))
    cheap, costly = sorted(rng.sample(range(1, high), 2))
    options = [{"time": fast, "cost": costly}, {"time": slow, "cost": cheap}]
    rng.shuffle(options)
    return [{"options": options, "priority": p} for p in ("time", "cost")]


def lookup_pair(rng, extended):
    zone = f"zone-{rng.randrange(16**7):07x}"
    suffixes = rng.sample(range(100, 999), 11 if extended else 5)
    records = [
        {"record_id": f"R{ref}", "zone": f"{zone}-{suffix}", "slots": rng.randrange(0, 100)}
        for ref, suffix in zip(rng.sample(range(10, 99), len(suffixes)), suffixes)
    ]
    index = rng.randrange(len(records))
    edited = records.copy()
    edited[index] = {**records[index], "zone": zone}
    return [{"zone": zone, "records": rows} for rows in (records, edited)]


def execution_pair(rng, extended):
    state = [rng.randrange(-12, 13) for _ in range(3)]
    count = rng.randrange(10, 17) if extended else rng.randrange(3, 9)
    program = []
    for i in range(count):
        d, s = rng.sample(range(3), 2)
        op = rng.choice(("add", "sub", "swap", "neg"))
        program.append([op, d] if op == "neg" else [op, d, s])
    edit = rng.randrange(count)
    d, s = rng.sample(range(3), 2)
    a, b = program.copy(), program.copy()
    a[edit], b[edit] = ["add", d, s], ["sub", d, s]
    return [{"registers": state, "program": seq} for seq in (a, b)]


PAIR = dict(zip(MODES, (preference_pair, lookup_pair, execution_pair)))


def target(config, q):
    if config == "plan_preference":
        return preferred(q["options"], q["priority"])
    if config == "grounded_lookup":
        return answer(q["zone"], q["records"])
    return {"registers": execute(q["registers"], q["program"])}


def omission_key(config, q):
    if config == "plan_preference":
        return dump(sorted(q["options"], key=lambda o: o["time"]))
    if config == "grounded_lookup":
        return q["zone"]
    return dump(q["registers"])


def generate():
    rng = Random(SEED)
    data = {}
    for config, (mode, task) in MODES.items():
        used_group = set()
        used_input = set()
        used_omissions = set()
        data[config] = {}
        for split, n in SIZES.items():
            rows = []
            for i in range(n):
                extended = split == "test" and i % 2 == 1
                for _ in range(1000):
                    inputs = [{"request": REQUESTS[config], **q} for q in PAIR[config](rng, extended)]
                    keys = {dump(q) for q in inputs}
                    signature = omission_key(config, inputs[0])
                    # No split reuse of scenarios, even if candidate ordering differs.
                    group = hashlib.sha256(dump(sorted(keys)).encode()).hexdigest()
                    if (group in used_group or keys & used_input or signature in used_omissions):
                        continue
                    if target(config, inputs[0]) == target(config, inputs[1]):
                        continue
                    break
                else:
                    raise ValueError(f"Failed to sample unique pair: {config}")
                used_group.add(group)
                used_input.update(keys)
                used_omissions.add(signature)
                rng.shuffle(inputs)
                for j, q in enumerate(inputs):
                    rows.append({
                        "schema": 1, "id": f"{group}-{j}", "group": group,
                        "mode": mode, "task": task, "split": split,
                        "input": q, "target": target(config, q),
                        "source": {"kind": "synthetic", "license": "CC0-1.0",
                                   "generator": "training_modes.py:generate/v1",
                                   "cohort": "extended" if extended else "standard"},
                    })
            rng.shuffle(rows)
            data[config][split] = rows
    return data


def valid_pair(config, a, b):
    if config == "plan_preference":
        return (a["options"] == b["options"] and {a["priority"], b["priority"]} == {"cost", "time"}
                and (a["options"][0]["cost"] - a["options"][1]["cost"])
                * (a["options"][0]["time"] - a["options"][1]["time"]) < 0)
    if config == "grounded_lookup":
        x, y = a["records"], b["records"]
        edits = [(r, s) for r, s in zip(x, y) if r != s]
        return (a["zone"] == b["zone"] and len(x) == len(y) and len(edits) == 1
                and a["zone"] in {edits[0][0]["zone"], edits[0][1]["zone"]}
                and {k:v for k,v in edits[0][0].items() if k != "zone"}
                == {k:v for k,v in edits[0][1].items() if k != "zone"})
    p, q = a["program"], b["program"]
    edits = [(x,y) for x,y in zip(p,q) if x != y]
    return (a["registers"] == b["registers"] and len(p) == len(q) and len(edits) == 1
            and {edits[0][0][0], edits[0][1][0]} == {"add", "sub"}
            and edits[0][0][1:] == edits[0][1][1:])


def validate(data):
    if set(data) != set(MODES):
        raise ValueError("Unexpected configs")
    counts = {}
    for config, splits in data.items():
        if set(splits) != set(SIZES):
            raise ValueError("Unexpected splits")
        groups, inputs, omissions, ids = set(), set(), set(), set()
        counts[config] = {}
        for split, rows in splits.items():
            pairs = defaultdict(list)
            for r in rows:
                q = r["input"]
                fingerprint = dump(q)
                if (fingerprint in inputs or r["id"] in ids or r["split"] != split or
                    (r["mode"], r["task"]) != MODES[config] or q["request"] != REQUESTS[config] or
                    r["source"]["license"] != "CC0-1.0" or r["target"] != target(config, q)):
                    raise ValueError("Duplicate, schema violation, or inconsistent target")
                inputs.add(fingerprint)
                ids.add(r["id"])
                pairs[r["group"]].append(r)
            extended = 0
            for group, pair in pairs.items():
                if len(pair) != 2 or group in groups:
                    raise ValueError("Pair incomplete or shared across splits")
                a, b = (r["input"] for r in pair)
                signature = omission_key(config, a)
                cohorts = {r["source"]["cohort"] for r in pair}
                if (signature != omission_key(config, b) or signature in omissions or
                    not valid_pair(config, a, b) or pair[0]["target"] == pair[1]["target"] or
                    cohorts not in ({"standard"}, {"extended"}) or
                    group != hashlib.sha256(dump(sorted([dump(a), dump(b)])).encode()).hexdigest()):
                    raise ValueError("Pair does not meet intervention contract")
                extended += cohorts == {"extended"}
                omissions.add(signature)
                groups.add(group)
            if len(rows) != 2*SIZES[split] or extended != (SIZES[split]//2 if split == "test" else 0):
                raise ValueError("Unexpected row/cohort sizes")
            counts[config][split] = len(rows)
    return counts


def controls(data):
    """Best possible exact-match score after withholding the changed field."""
    fields = {"plan_preference": ("priority", "plan_without_priority_upper_bound"),
              "grounded_lookup": ("records", "qa_without_records_upper_bound"),
              "state_execution": ("program", "execution_without_program_upper_bound")}
    out = {s: {} for s in SIZES}
    for config, (field, name) in fields.items():
        for split, rows in data[config].items():
            buckets = defaultdict(lambda: defaultdict(int))
            for r in rows:
                x = {k:v for k,v in r["input"].items() if k != field}
                buckets[dump(x)][dump(r["target"])] += 1
            out[split][name] = sum(max(t.values()) for t in buckets.values())/len(rows)
    return out


def build():
    dataset = generate()
    counts = validate(dataset)
    for config, splits in dataset.items():
        dest = ROOT / "data" / config
        dest.mkdir(parents=True, exist_ok=True)
        for split, rows in splits.items():
            raw = ("\n".join(map(dump, rows)) + "\n").encode()
            (dest/f"{split}.jsonl.gz").write_bytes(gzip.compress(raw, mtime=0))
    notes = ROOT / "data" / "training-modes"
    notes.mkdir(parents=True, exist_ok=True)
    (notes/"baseline.json").write_text(json.dumps(controls(dataset), indent=2)+"\n", encoding="utf-8")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build"])
    parser.parse_args()
    print(json.dumps(build(), sort_keys=True))
