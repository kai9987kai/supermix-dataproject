"""Minimal-change cross-modal pairs with explicit intervention metadata."""
from collections import defaultdict
from random import Random

INTERVENTIONS = {
    "image_switch": "asset:image",
    "audio_switch": "asset:audio",
    "scoring_rule": "input:rules",
    "table_cell": "input:rows",
}

def add_contrast(root, buckets, asset, png, wav):
    shapes = ("disc","square","diamond")
    for i in range(128):
        rng = Random(70153+i)
        group = f"contrast-v4-{i:03d}"
        band = i%16
        split = "validation" if band<3 else "test" if band<6 else "train"
        size = 86+i%11
        colour = (200, 20+i, 60+(7*i)%150)
        shape = rng.choice(shapes)
        alt_shape = rng.choice([s for s in shapes if s!=shape])
        n = rng.randint(2,7)
        alt_n = rng.choice([j for j in range(2,8) if j!=n])
        image, alt_image = [
            {"role":"image",**asset(root,"image",f"{group}-{j}","png",png(size,colour,s))}
            for j,s in enumerate((shape,alt_shape))]
        audio, alt_audio = [
            {"role":"audio",**asset(root,"audio",f"{group}-{j}","wav",wav(2200+i*8,k))}
            for j,k in enumerate((n,alt_n))]

        def pair(task, a, b):
            pid = f"{group}-{task}"
            versions = (a,b) if rng.randrange(2)==0 else (b,a)
            for side,(question,media,answer) in zip(("a","b"),versions):
                buckets["contrast",split].append({
                    "schema":1,"id":f"{pid}-{side}","group":group,"split":split,"mode":"contrast",
                    "task":task,"input":question,"assets":media,"target":answer,
                    "pair":{"id":pid,"side":side,"changed":INTERVENTIONS[task]},
                    "source":{"kind":"synthetic","generator":"contrast.py:add_contrast",
                              "license":"CC0-1.0","license_url":"https://creativecommons.org/publicdomain/zero/1.0/"}
                })

        claim = {"shape":shape,"pulse_count":n}
        matching = {"matches":True,"mismatched_fields":[]}
        for task, request, altered, field in [
            ("image_switch","Check the pictured shape and audible tone count against the report.",[alt_image,audio],"shape"),
            ("audio_switch","Verify the report using both the central shape and the number of tones.",[image,alt_audio],"pulse_count"),
        ]:
            question = {"request":request,"reported":claim}
            pair(task,(question,[image,audio],matching),
                 (question,altered,{"matches":False,"mismatched_fields":[field]}))

        rate, alternative_rate = rng.sample(range(2,14),2)
        start = rng.randint(0,25)
        def score(points):
            return ({"request":"Calculate the ending score after all audible tones.",
                     "rules":{"starting_score":start,"points_per_tone":points}},
                    [audio],{"final_score":start+n*points})
        pair("scoring_rule",score(rate),score(alternative_rate))

        order = rng.sample(list(shapes),3)
        codes = rng.sample(range(100,500),4)
        def lookup(change):
            rows = [[s, codes[3] if change and s==shape else codes[j]] for j,s in enumerate(order)]
            return ({"request":"Return the lookup code for the pictured shape.",
                     "columns":["shape","code"],"rows":rows},
                    [image],{"code":dict(rows)[shape]})
        pair("table_cell",lookup(False),lookup(True))

def changed_leaves(a,b,prefix=()):
    if type(a) is not type(b):
        return [prefix]
    if isinstance(a,dict) and a.keys()==b.keys():
        return [leaf for k in sorted(a) for leaf in changed_leaves(a[k],b[k],prefix+(k,))]
    if isinstance(a,list) and len(a)==len(b):
        return [leaf for i,(x,y) in enumerate(zip(a,b)) for leaf in changed_leaves(x,y,prefix+(i,))]
    return [] if a==b else [prefix]

def validate_pairs(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["pair"]["id"]].append(row)
    for pid,members in grouped.items():
        error = ValueError(f"Contrast pair {pid}: expected one declared intervention and different targets")
        if len(members)!=2:
            raise error
        a,b = members
        task=a["task"]
        expected=INTERVENTIONS.get(task)
        if (not expected or {r["pair"]["side"] for r in members}!={"a","b"}
            or any(r["pair"]["changed"]!=expected for r in members)
            or any(a[k]!=b[k] for k in ("group","split","task")) or a["target"]==b["target"]):
            raise error
        left,right=({x["role"]:x["sha256"] for x in row["assets"]} for row in members)
        if left.keys()!=right.keys():
            raise error
        media_changes=[r for r in left if left[r]!=right[r]]
        input_changes=changed_leaves(a["input"],b["input"])
        if task in {"image_switch","audio_switch"}:
            if input_changes or media_changes != [expected.split(":")[1]]:
                raise error
        elif task=="scoring_rule":
            if media_changes or input_changes != [("rules","points_per_tone")]:
                raise error
        elif media_changes or len(input_changes)!=1 or len(input_changes[0])!=3 or input_changes[0][0]!="rows" or input_changes[0][-1]!=1:
            raise error
