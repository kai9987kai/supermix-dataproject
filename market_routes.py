"""Fictional visual market budgeting with exact route costs."""
from collections import defaultdict, deque
from hashlib import sha256
from itertools import product
from random import Random
import gzip

from ledger_reconciliation import ROOT, pack

GROUPS = {"train":1200,"validation":200,"test":200}
RULE = ("The map uses 0=wall, 1=walkable, 2=start, 3=stall A and 4=stall B. "
        "Find a shortest one-way path to each stall with four-direction moves. "
        "Each step of the round trip costs the given cents per step. Multiply "
        "unit price by quantity, add the stall fee and subtract the coupon only "
        "if quantity meets its minimum. Pick the lowest total including travel; "
        "break ties by stall name. Return stall, one-way steps, goods cost, total "
        "and whether that total is within the budget. Skip unreachable stalls.")


def solve(x, straight=False):
    g=x["map"]
    start=next((c,r) for r,row in enumerate(g) for c,v in enumerate(row) if v==2)
    distances={start:0}
    q=deque([start])
    while q:
        c,r=q.popleft()
        for a,b in ((c+1,r),(c-1,r),(c,r+1),(c,r-1)):
            if 0<=b<len(g) and 0<=a<len(g[b]) and g[b][a] and (a,b) not in distances:
                distances[a,b]=distances[c,r]+1
                q.append((a,b))
    lookup={r["stall"]:r for r in x["prices"]}
    choices=[]
    for r,row in enumerate(g):
        for c,v in enumerate(row):
            if v not in (3,4) or ((c,r) not in distances and not straight):
                continue
            name="AB"[v-3]
            p=lookup[name]
            steps=abs(c-start[0])+abs(r-start[1]) if straight else distances[c,r]
            goods=p["unit"]*x["quantity"]+p["fee"]
            if x["quantity"]>=p["minimum"]:
                goods-=p["coupon"]
            choices.append((goods+2*x["step_fee"]*steps,name,steps,goods))
    if not choices:
        return dict(stall=None,steps=None,goods=None,total=None,within_budget=False)
    total,name,steps,goods=min(choices)
    return dict(stall=name,steps=steps,goods=goods,total=total,within_budget=total<=x["budget"])


def make_cases(rng,extended):
    near=rng.randint(4,6)
    far=near+rng.randint(6,9) if extended else near+rng.randint(1,3)
    back=rng.randint(2,4) if extended else rng.randint(1,2)
    width=far+(rng.randint(4,6) if extended else rng.randint(2,4))
    grid=[[0]*width for _ in range(9)]
    for y in range(1,6):
        grid[y][1]=1
    for c in range(1,near+1):
        grid[1][c]=1
    for c in range(1,far+1):
        grid[5][c]=1
    for y in range(5,8):
        grid[y][far]=1
    for c in range(far-back,far+1):
        grid[7][c]=1
    grid[3][1]=2
    maps=[]
    turns=rng.randrange(4)
    mirror=rng.randrange(2)
    for i in range(2):
        g=[row[:] for row in grid]
        g[1][near],g[7][far-back] = 3+i,4-i
        if mirror:
            g=[r[::-1] for r in g]
        for _ in range(turns):
            g=[list(r) for r in zip(*g[::-1])]
        maps.append(g)
    steps=[near+1,far+3+back]
    fee=rng.randint(4,25)
    quantity=rng.randint(2,8)
    unit=rng.randint(35,430)
    setup=rng.randint(7,130)
    minimum=rng.choice([quantity-1,quantity,quantity+1])
    coupon=rng.randint(4,30)
    base=unit*quantity+setup-(coupon if quantity>=minimum else 0)
    swing=2*fee*(steps[1]-steps[0])
    difference=max(1,swing+rng.choice([-2*fee,0,2*fee]))
    budget=base+2*fee*steps[0]+rng.choice([-1,0,2*fee,difference])
    reverse=rng.randrange(2)
    tables=[]
    for j in range(2):
        tbl=[dict(stall=c,unit=unit,fee=setup+((k+j)%2)*difference,
                  coupon=coupon,minimum=minimum) for k,c in enumerate("AB")]
        tables.append(tbl[::-1] if reverse else tbl)
    for i,j in product((0,1),repeat=2):
        total,name,length,goods=min(
            (base+((k+j)%2)*difference+2*fee*steps[(k+i)%2],
             c,steps[(k+i)%2],base+((k+j)%2)*difference)
            for k,c in enumerate("AB"))
        yield dict(request=RULE,map=maps[i],prices=tables[j],quantity=quantity,step_fee=fee,budget=budget),dict(
            stall=name,steps=length,goods=goods,total=total,within_budget=total<=budget)


def generate():
    splits={}
    for salt,(split,n) in enumerate(GROUPS.items()):
        rng=Random(917343+salt)
        rows=[]
        for i in range(n):
            batch=list(make_cases(rng,split=="test" and i%2==0))
            group=sha256(pack(batch).encode()).hexdigest()
            rng.shuffle(batch)
            for j,(x,y) in enumerate(batch):
                rows.append(dict(schema=1,id=f"{group}-{j}",group=group,split=split,
                                 mode="image+table+text",task="minimum_market_cost",
                                 input=x,target=y,source=dict(kind="synthetic",license="CC0-1.0",
                                                               generator="market_routes.py:generate/v1")))
        rng.shuffle(rows)
        splits[split]=rows
    return splits


def validate(splits):
    if set(splits)!=set(GROUPS):
        raise ValueError("Invalid splits")
    seen,prior_groups=set(),set()
    stats={}
    for split,rows in splits.items():
        groups=defaultdict(list)
        straight=winner=wide=0
        for r in rows:
            x=r["input"]
            raw=pack(x)
            if (raw in seen or r["group"] in prior_groups or r["split"]!=split
                    or r["source"]["license"]!="CC0-1.0" or solve(x)!=r["target"]):
                raise ValueError("Duplicate or incorrect example")
            seen.add(raw)
            groups[r["group"]].append(r)
            est=solve(x,True)
            straight+=est==r["target"]
            winner+=est["stall"]==r["target"]["stall"]
            wide+=max(len(x["map"]),len(x["map"][0]))>13
        for rs in groups.values():
            if len(rs)!=4 or len({r["id"] for r in rs})!=4:
                raise ValueError("Invalid crossed group")
            for key in ("map","prices"):
                pairs=defaultdict(list)
                for r in rs:
                    pairs[pack({k:v for k,v in r["input"].items() if k!=key})].append(r["target"])
                if len(pairs)!=2 or any(len(p)!=2 or p[0]==p[1] for p in pairs.values()):
                    raise ValueError("Missing-factor shortcut can solve a pair")
        if len(groups)!=GROUPS[split] or wide!=(len(rows)//2 if split=="test" else 0):
            raise ValueError("Invalid group count")
        prior_groups.update(groups)
        stats[split]=dict(rows=len(rows),groups=len(groups),wide_rows=wide,
                          obstacle_blind_exact_accuracy=straight/len(rows),
                          obstacle_blind_stall_accuracy=winner/len(rows),missing_factor_exact_ceiling=.5)
    return stats


def build():
    ds=generate()
    metrics=validate(ds)
    out=ROOT/"data"/"market_routes"
    out.mkdir(parents=True,exist_ok=True)
    for s,rs in ds.items():
        (out/f"{s}.jsonl.gz").write_bytes(gzip.compress(("\n".join(map(pack,rs))+"\n").encode(),mtime=0))
    (out/"baseline.json").write_bytes((pack(metrics)+"\n").encode())
    return metrics


if __name__=="__main__":
    print(pack(build()))
