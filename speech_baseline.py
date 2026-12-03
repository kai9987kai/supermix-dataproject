"""Run a train-only nearest-centroid baseline on the spoken-digit snapshots."""
import gzip
import json
from pathlib import Path
from speech import verify

ROOT = Path(__file__).resolve().parent/"data"/"speech"

def rows(split):
    with gzip.open(ROOT/f"{split}.jsonl.gz","rt",encoding="utf-8") as inp:
        for line in inp:
            r=json.loads(line)
            yield [v for frame in r["input"]["log_bands"] for v in frame],r["target"]["digit"]

def fit(training):
    total={}
    count={}
    for x,y in training:
        acc=total.setdefault(y,[0]*len(x))
        for j,v in enumerate(x):
            acc[j]+=v
        count[y]=count.get(y,0)+1
    return {y:[v/count[y] for v in xs] for y,xs in total.items()}

def predict(x,means):
    return min(means,key=lambda y:(sum((a-b)**2 for a,b in zip(x,means[y])),y))

def main():
    verify(ROOT)
    means=fit(rows("train"))
    result={"method":"nearest_centroid_euclidean","fit_split":"train"}
    for split in ("validation","test"):
        n=hits=0
        for x,y in rows(split):
            n+=1
            hits+=predict(x,means)==y
        result[split]={"correct":hits,"rows":n,"accuracy":hits/n}
    print(json.dumps(result,indent=2,sort_keys=True))

if __name__=="__main__":
    main()
