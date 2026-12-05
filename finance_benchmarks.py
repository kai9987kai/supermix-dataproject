"""Fictional finance arithmetic benchmarks. All money fields are integer cents."""
from collections import defaultdict
import gzip
from hashlib import sha256
from itertools import product
from random import Random

from ledger_reconciliation import ROOT, pack

GROUPS = {"train":1200,"validation":200,"test":200}
CASH_RULE = ("Amounts are integer cents. Starting from the given opening balance, "
             "apply each day's net receipts and bills, regardless of row order. "
             "Report closing balance, the minimum of opening and all end-of-day "
             "balances, and the first day closing below zero, or null.")
QUOTE_RULE = ("Amounts are integer cents. Upfront due is deposit plus setup fee. "
              "Each monthly bill is installment plus service fee, and the last bill "
              "also includes the closing fee. Keep offers whose upfront and highest "
              "monthly bill both fit the stated caps, inclusively. Choose the lowest "
              "all-in total, breaking ties by alphabetically earlier offer ID. "
              "Report the offer and its upfront, highest monthly and total charges, or no offer.")


def solve_cash(x, use_dates=True):
    opening=x["opening"]
    by_day=defaultdict(int)
    for day,amount in x["events"]:
        if not 1<=day<=x["days"]:
            raise ValueError("Invalid event day")
        by_day[day]+=amount
    if not use_dates:
        close=opening+sum(by_day.values())
        return {"closing":close,"minimum":min(opening,close),
                "first_shortfall":x["days"] if close<0 else None}
    balance=minimum=opening
    shortfall=None
    for day,d in sorted(by_day.items()):
        balance+=d
        minimum=min(minimum,balance)
        if balance<0 and shortfall is None:
            shortfall=day
    return {"closing":balance,"minimum":minimum,"first_shortfall":shortfall}


def solve_quotes(x,use_fees=True):
    options=[]
    for p in x["offers"]:
        setup,service,closing = (p[k] if use_fees else 0 for k in ("setup","service","closing_fee"))
        upfront=p["deposit"]+setup
        monthly=p["installment"]+service
        peak=monthly+closing
        total=upfront+p["months"]*monthly+closing
        if upfront<=x["upfront_cap"] and peak<=x["monthly_cap"]:
            options.append((total,p["id"],upfront,peak))
    if not options:
        return {"offer":None,"upfront":None,"peak_monthly":None,"total":None}
    total,opt,upfront,peak=min(options)
    return {"offer":opt,"upfront":upfront,"peak_monthly":peak,"total":total}


def cash_cases(rng,long):
    n=rng.randint(15,20) if long else rng.randint(7,10)
    invoice=rng.randint(10000,130000)
    day=rng.randint(11,n-2) if long else rng.randint(4,n-2)
    amount=rng.randint(100,invoice//5)
    other=rng.randint(100,invoice//5)
    low=invoice-rng.randint(200,invoice//3)
    high=invoice+rng.randint(200,invoice//3)
    schedules=[[[1,amount],[2,-amount],[day,-invoice],[t,invoice],[n,other]]
               for t in (day-1,day+1)]
    # Give both variants the same presentation permutation.
    order=rng.sample(range(5),5)
    return [(dict(request=CASH_RULE,days=n,opening=o,events=[s[k] for k in order]),
             dict(closing=o+other,minimum=o if j==0 else o-invoice,
                  first_shortfall=day if j==1 and o<invoice else None))
            for o,j in product((low,high),(0,1)) for s in [schedules[j]]]


def quote_cases(rng,long):
    d=rng.randint(100,1200)
    low=rng.randint(20*d,30*d)
    high=low+6*d
    length=rng.randint(10,13) if long else rng.randint(4,7)
    balloon=rng.randint(1,d) if long else 0
    deposit=rng.randint(1000,25000)
    setup=rng.randint(1,3000)
    cap=deposit+setup+rng.randint(0,4*d)
    installment_a=low+2*d-rng.randint(1,d)
    installment_b=low-d-rng.randint(1,d)
    a=dict(id="A",months=length,deposit=deposit,setup=setup,installment=installment_a,
           service=low+2*d-installment_a,closing_fee=balloon)
    b=dict(id="B",months=length+4,deposit=deposit,setup=setup,installment=installment_b,
           service=low-d-installment_b,closing_fee=balloon)
    aa={**a,"setup":cap-deposit+rng.randint(1,d)}
    bb={**b,"service":b["service"]+2*d}
    tables=[[a,b],[aa,bb]]
    if rng.randrange(2):
        for t in tables:
            t.reverse()
    outputs={
        (0,0):("B",length+4,low-d),
        (0,1):("A",length,low+2*d),
        (1,0):(None,None,None),
        (1,1):("B",length+4,low+d),
    }
    result=[]
    for j,k in product((0,1),repeat=2):
        offer,count,monthly=outputs[j,k]
        upfront=deposit+setup
        answer=dict(offer=offer,upfront=upfront,peak_monthly=monthly+balloon,
                    total=upfront+monthly*count+balloon) if offer else dict(
                        offer=None,upfront=None,peak_monthly=None,total=None)
        result.append((dict(request=QUOTE_RULE,offers=tables[j],upfront_cap=cap,
                            monthly_cap=(low,high)[k]),answer))
    return result


MODES={
    "cashflow_timing":(cash_cases,solve_cash,("opening","events"),"replay_cashflow"),
    "installment_quotes":(quote_cases,solve_quotes,("offers","monthly_cap"),"compare_installment_quotes"),
}


def generate(name):
    cases,_,_,task=MODES[name]
    result={}
    for salt,(split,n) in enumerate(GROUPS.items()):
        rng=Random(729790+salt+100*(name=="installment_quotes"))
        rows=[]
        for i in range(n):
            batch=cases(rng,split=="test" and i%2==0)
            group=sha256(pack(batch).encode()).hexdigest()
            rng.shuffle(batch)
            for j,(x,y) in enumerate(batch):
                rows.append(dict(schema=1,id=f"{group}-{j}",group=group,split=split,mode="table+text",
                                 task=task,input=x,target=y,source=dict(kind="synthetic",license="CC0-1.0",
                                                                       generator=f"finance_benchmarks.py:{name}/v1")))
        rng.shuffle(rows)
        result[split]=rows
    return result


def validate(name,splits):
    _,solve,factors,_=MODES[name]
    if set(splits)!=set(GROUPS):
        raise ValueError("Invalid splits")
    seen,seen_groups=set(),set()
    out={}
    for split,rows in splits.items():
        groups=defaultdict(list)
        shifted=right=decision_right=0
        for r in rows:
            x=r["input"]
            fingerprint=pack(x)
            if (fingerprint in seen or r["group"] in seen_groups or r["split"]!=split
                    or r["source"]["license"]!="CC0-1.0" or solve(x)!=r["target"]):
                raise ValueError("Duplicate or incorrect case")
            seen.add(fingerprint)
            groups[r["group"]].append(r)
            shifted += x["days"]>10 if name=="cashflow_timing" else min(p["months"] for p in x["offers"])>=10
            shortcut=solve(x,False)
            right += shortcut==r["target"]
            key="first_shortfall" if name=="cashflow_timing" else "offer"
            decision_right += shortcut[key]==r["target"][key]
        for rs in groups.values():
            if len(rs)!=4 or len({r["id"] for r in rs})!=4:
                raise ValueError("Malformed contrast group")
            for factor in factors:
                pairs=defaultdict(list)
                for r in rs:
                    pairs[pack({k:v for k,v in r["input"].items() if k!=factor})].append(r["target"])
                if len(pairs)!=2 or any(len(ps)!=2 or ps[0]==ps[1] for ps in pairs.values()):
                    raise ValueError("Both input factors must be necessary")
        if len(groups)!=GROUPS[split] or shifted!=(len(rows)//2 if split=="test" else 0):
            raise ValueError("Invalid holdout")
        seen_groups.update(groups)
        out[split]=dict(rows=len(rows),groups=len(groups),held_out=shifted,
                        shortcut_exact_accuracy=right/len(rows),
                        shortcut_decision_accuracy=decision_right/len(rows),missing_factor_exact_ceiling=.5)
    return out


def build(name):
    ds=generate(name)
    metrics=validate(name,ds)
    p=ROOT/"data"/name
    p.mkdir(parents=True,exist_ok=True)
    for split,rs in ds.items():
        (p/f"{split}.jsonl.gz").write_bytes(gzip.compress(("\n".join(map(pack,rs))+"\n").encode(),mtime=0))
    (p/"baseline.json").write_bytes((pack(metrics)+"\n").encode())
    return metrics


if __name__=="__main__":
    print(pack({name:build(name) for name in MODES}))
