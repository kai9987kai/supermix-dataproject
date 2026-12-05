"""Fictional invoice reconciliation across receipts, allocations and credits."""
from collections import defaultdict
from hashlib import sha256
from itertools import product
from random import Random
import gzip

from ledger_reconciliation import ROOT, pack

GROUPS={"train":1200,"validation":200,"test":200}
RULE=("All amounts are integer cents. For the queried invoice, join each allocation "
      "to its receipt ID. Count only allocated payment whose receipt posted on or "
      "before the cutoff, and credits written against that invoice on or before it. "
      "An unallocated receipt does not pay an invoice. Report allocated payment, "
      "credit applied, outstanding principal, and status: settled if zero, overdue "
      "if positive and the cutoff day is after due day, otherwise open.")


def solve(x,ignore_cutoff=False):
    invoices={i["id"]:i for i in x["invoices"]}
    receipts={r["id"]:r for r in x["receipts"]}
    if len(invoices)!=len(x["invoices"]) or len(receipts)!=len(x["receipts"]):
        raise ValueError("Duplicate invoice or receipt")
    paid=credit=0
    allocated=defaultdict(int)
    q=x["query"]
    cutoff=x["cutoff"]
    for line in x["allocations"]:
        inv,rid,amount=line
        if inv not in invoices or rid not in receipts or amount<=0:
            raise ValueError("Invalid allocation")
        allocated[rid]+=amount
        if inv==q and (ignore_cutoff or receipts[rid]["posted"]<=cutoff):
            paid+=amount
    if any(total>receipts[rid]["amount"] for rid,total in allocated.items()):
        raise ValueError("Overallocated receipt")
    for inv,day,amount in x["credits"]:
        if inv not in invoices or amount<=0:
            raise ValueError("Invalid credit")
        if inv==q and (ignore_cutoff or day<=cutoff):
            credit+=amount
    remaining=invoices[q]["principal"]-paid-credit
    if remaining<0:
        raise ValueError("Overpaid target")
    return dict(paid=paid,credit=credit,remaining=remaining,
                status="settled" if remaining==0 else "overdue" if cutoff>invoices[q]["due"] else "open")


def make_group(rng,extended):
    n=rng.randint(4,6) if extended else 2
    ids=[f"I{i}" for i in rng.sample(range(10000,99999),n)]
    target,*others=ids
    due=rng.randint(25,35) if extended else rng.randint(8,15)
    cutoffs=[due-2,due+3]
    principal=rng.randint(5000,110000)
    p=rng.randint(principal//5,principal//2)
    delta=rng.randint(100,p//2)
    credit=rng.randint(50,principal//5)
    later=principal-p-credit
    invoices=[dict(id=target,principal=principal,due=due)]
    invoices += [dict(id=i,principal=rng.randint(principal,2*principal),due=due+rng.randint(-3,6))
                 for i in others]
    rng.shuffle(invoices)
    first,second,extra=[f"R{i}" for i in rng.sample(range(10000,99999),3)]
    transfers=[rng.randint(100,3000) for _ in others]
    leftovers=[rng.randint(50,1300) for _ in others]
    receipts=[dict(id=first,posted=due-3,amount=p+sum(transfers)),
              dict(id=second,posted=due+2,amount=later+sum(leftovers)),
              dict(id=extra,posted=due+4,amount=rng.randint(80,5000))]
    rng.shuffle(receipts)
    credits=[[target,due+1,credit],[others[0],due-3,rng.randint(1,75)]]
    rng.shuffle(credits)
    base=[[target,first,p]]
    base += [[i,first,a] for i,a in zip(others,transfers)]
    base += [[target,second,later]]+[[i,second,a] for i,a in zip(others,leftovers)]
    alt=[a[:] for a in base]
    alt[0][-1]-=delta
    alt[1][-1]+=delta
    order=rng.sample(range(len(base)),len(base))
    for i,j in product((0,1),repeat=2):
        alloc=(base,alt)[i]
        paid=p-i*delta+j*later
        applied=j*credit
        remaining=principal-paid-applied
        yield (dict(request=RULE,query=target,cutoff=cutoffs[j],invoices=invoices,
                    receipts=receipts,allocations=[alloc[k] for k in order],credits=credits),
               dict(paid=paid,credit=applied,remaining=remaining,
                    status="settled" if remaining==0 else "overdue" if j else "open"))


def generate():
    splits={}
    for salt,(split,n) in enumerate(GROUPS.items()):
        rng=Random(886171+salt)
        rows=[]
        for i in range(n):
            batch=list(make_group(rng,split=="test" and i%2==0))
            group=sha256(pack(batch).encode()).hexdigest()
            rng.shuffle(batch)
            for j,(x,y) in enumerate(batch):
                rows.append(dict(schema=1,id=f"{group}-{j}",group=group,split=split,
                                 mode="table+text",task="invoice_allocation_as_of",
                                 input=x,target=y,source=dict(kind="synthetic",license="CC0-1.0",
                                                               generator="invoice_allocations.py:generate/v1")))
        rng.shuffle(rows)
        splits[split]=rows
    return splits


def validate(splits):
    if set(splits)!=set(GROUPS):
        raise ValueError("Invalid splits")
    seen,all_groups=set(),set()
    metrics={}
    for split,rows in splits.items():
        groups=defaultdict(list)
        leaked=extended=0
        for r in rows:
            x=r["input"]
            fingerprint=pack(x)
            if (r["split"]!=split or fingerprint in seen or r["group"] in all_groups
                    or r["source"]["license"]!="CC0-1.0" or solve(x)!=r["target"]):
                raise ValueError("Duplicate or incorrect invoice case")
            seen.add(fingerprint)
            groups[r["group"]].append(r)
            leaked += solve(x,True)==r["target"]
            extended += len(x["invoices"])>2
        for rs in groups.values():
            if len(rs)!=4 or len({r["id"] for r in rs})!=4:
                raise ValueError("Invalid contrast group")
            for missing in ("allocations","cutoff"):
                visible=defaultdict(list)
                for r in rs:
                    visible[pack({k:v for k,v in r["input"].items() if k!=missing})].append(r["target"])
                if len(visible)!=2 or any(len(p)!=2 or p[0]==p[1] for p in visible.values()):
                    raise ValueError("Missing factor distinguishes matched answers")
        if len(groups)!=GROUPS[split] or extended!=(len(rows)//2 if split=="test" else 0):
            raise ValueError("Invalid split or holdout")
        all_groups.update(groups)
        metrics[split]=dict(rows=len(rows),groups=len(groups),extended_rows=extended,
                            ignore_cutoff_exact_accuracy=leaked/len(rows),missing_factor_exact_ceiling=.5,
                            missing_factor_group_ceiling=0)
    return metrics


def build():
    splits=generate()
    metrics=validate(splits)
    p=ROOT/"data"/"invoice_allocations"
    p.mkdir(parents=True,exist_ok=True)
    for s,rows in splits.items():
        (p/f"{s}.jsonl.gz").write_bytes(gzip.compress(("\n".join(map(pack,rows))+"\n").encode(),mtime=0))
    (p/"baseline.json").write_bytes((pack(metrics)+"\n").encode())
    return metrics


if __name__=="__main__":
    print(pack(build()))
