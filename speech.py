"""Build a small speaker-disjoint spoken-digit feature snapshot from FSDD."""
from __future__ import annotations
import argparse
from collections import Counter
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import re
import struct
from urllib.request import build_opener, HTTPRedirectHandler, Request
import wave
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
REVISION = "26eb9aaf76e81b692f806f9140c2d2777410d7a1"
SOURCE = "https://github.com/Jakobovski/free-spoken-digit-dataset"
ARCHIVE = "https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/"+REVISION
ARCHIVE_SHA = "beaca4fb849cad13103b2cffba913b3d7fdb5f15222da4ddd07187b3c38a757a"
LICENSE = "CC-BY-SA-4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
SPEAKERS = {"train":("george","jackson","lucas","yweweler"),"validation":("nicolas",),"test":("theo",)}
SPLIT = {s:k for k,ss in SPEAKERS.items() for s in ss}
RATE,FRAME,STEPS,BANDS = 8000,128,20,16
FORMAT = "peak-normalised-hann-fft-linear-16band-log6bit-v1"
HANN = tuple(0.5-0.5*math.cos(2*math.pi*j/(FRAME-1)) for j in range(FRAME))
REVERSE = tuple(int(f"{j:07b}"[::-1],2) for j in range(FRAME))
TWIDDLE = {span:tuple(complex(math.cos(-2*math.pi*j/span),math.sin(-2*math.pi*j/span)) for j in range(span//2))
           for span in (2,4,8,16,32,64,128)}
CAP = 32_000_000

def digest(data):
    return hashlib.sha256(data).hexdigest()

def dump(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)

def recording_id(name):
    match=re.fullmatch(r"([0-9])_([a-z]+)_([0-9]{1,2})\.wav",name)
    if not match or match[2] not in SPLIT or int(match[3])>=50:
        raise ValueError(f"Invalid recording identifier: {name}")
    return int(match[1]),match[2],int(match[3])

def bands(samples):
    v=[complex(samples[j]*HANN[j]) for j in REVERSE]
    for span,w in TWIDDLE.items():
        half=span//2
        for offset in range(0,FRAME,span):
            for j,t in enumerate(w):
                a=v[offset+j]
                z=v[offset+j+half]*t
                v[offset+j],v[offset+j+half]=a+z,a-z
    width=FRAME//2//BANDS
    result=[]
    for i in range(BANDS):
        power=sum(v[k].real**2+v[k].imag**2 for k in range(i*width+1,(i+1)*width+1))/(width*FRAME**2)
        scaled=round((10*math.log10(max(1e-8,power))+80)*63/80)
        result.append(max(0,min(63,scaled)))
    return result

def extract(raw):
    with wave.open(io.BytesIO(raw),"rb") as f:
        size=f.getnframes()
        if f.getnchannels()!=1 or f.getsampwidth()!=2 or f.getframerate()!=RATE or not 1<=size<=RATE*6:
            raise ValueError("Expected mono 16-bit PCM and 8 kHz")
        values=struct.unpack(f"<{size}h",f.readframes(size))
    peak=max(map(abs,values))
    if peak==0:
        raise ValueError("Silent recording")
    pcm=[0.0]*(FRAME//2)+[x/peak for x in values]+[0.0]*(FRAME//2)
    offsets=[round((size-1)*(i+0.5)/STEPS) for i in range(STEPS)]
    return [bands(pcm[offset:offset+FRAME]) for offset in offsets]

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

def open_archive(path):
    if path:
        with path.open("rb") as f:
            raw=f.read(CAP+1)
    else:
        req=Request(ARCHIVE,headers={"User-Agent":"SupermixDataProject/0.1 (+https://github.com/kai9987kai/supermix-dataproject)"})
        with build_opener(NoRedirect).open(req,timeout=30) as f:
            raw=f.read(CAP+1)
    if len(raw)>CAP or digest(raw)!=ARCHIVE_SHA:
        raise ValueError("FSDD archive checksum or size failed")
    return ZipFile(io.BytesIO(raw))

def build(base,archive_path):
    rows={s:[] for s in SPEAKERS}
    with open_archive(archive_path) as archive:
        prefix=f"free-spoken-digit-dataset-{REVISION}/recordings/"
        for item in sorted(archive.infolist(),key=lambda i:i.filename):
            if not item.filename.startswith(prefix) or item.is_dir():
                continue
            filename=item.filename[len(prefix):]
            digit,speaker,take=recording_id(filename)
            if item.file_size>128_000:
                raise ValueError("FSDD WAV exceeds byte limit")
            raw=archive.read(item)
            split=SPLIT[speaker]
            rows[split].append({
                "schema":1,"id":f"fsdd-{speaker}-{digit}-{take:02d}","mode":"audio",
                "task":"spoken_digit","split":split,"group":f"fsdd-speaker-{speaker}",
                "input":{"log_bands":extract(raw),"sample_rate_hz":RATE,"format":FORMAT},
                "target":{"digit":digit},
                "source":{"kind":"licensed","dataset":"Free Spoken Digit Dataset","revision":REVISION,
                          "speaker":speaker,"file":filename,"wav_sha256":digest(raw),"license":LICENSE}
            })
    base.mkdir(parents=True,exist_ok=True)
    manifest={"schema":1,"dataset":"Free Spoken Digit Dataset","source":SOURCE,"archive":ARCHIVE,
              "revision":REVISION,"archive_sha256":ARCHIVE_SHA,"license":LICENSE,
              "license_url":LICENSE_URL,"feature_format":FORMAT,"shards":{}}
    for split,records in rows.items():
        payload=("".join(dump(r)+"\n" for r in records)).encode()
        path=base/f"{split}.jsonl.gz"
        with path.open("wb") as f:
            with gzip.GzipFile(filename="",fileobj=f,mode="wb",mtime=0,compresslevel=6) as z:
                z.write(payload)
        manifest["shards"][split]={"rows":len(records),"speakers":list(SPEAKERS[split]),
                                  "labels":dict(Counter(str(r["target"]["digit"]) for r in records)),
                                  "sha256":digest(path.read_bytes())}
    (base/"manifest.json").write_bytes((json.dumps(manifest,indent=2,sort_keys=True)+"\n").encode())
    return verify(base)

def verify(base):
    data=json.loads((base/"manifest.json").read_bytes())
    if (data["schema"]!=1 or data["revision"]!=REVISION or data["archive"]!=ARCHIVE or data["archive_sha256"]!=ARCHIVE_SHA
        or data["license"]!=LICENSE or data["license_url"]!=LICENSE_URL or data["feature_format"]!=FORMAT or set(data["shards"])!=set(SPEAKERS)):
        raise ValueError("Invalid speech manifest")
    seen=set()
    digests={}
    counts={}
    for split,speakers in SPEAKERS.items():
        raw=(base/f"{split}.jsonl.gz").read_bytes()
        meta=data["shards"][split]
        if digest(raw)!=meta["sha256"] or meta["speakers"]!=list(speakers):
            raise ValueError(f"Invalid speech shard: {split}")
        groups=Counter()
        for line in gzip.decompress(raw).splitlines():
            row=json.loads(line)
            src=row["source"]
            digit,speaker,take=recording_id(src["file"])
            label=row["target"]["digit"]
            x=row["input"]
            sha=src["wav_sha256"]
            if (row["id"]!=f"fsdd-{speaker}-{digit}-{take:02d}" or row["id"] in seen
                or row["schema"]!=1 or row["mode"]!="audio" or row["task"]!="spoken_digit" or row["split"]!=split
                or speaker not in speakers or src["speaker"]!=speaker or row["group"]!=f"fsdd-speaker-{speaker}"
                or src["revision"]!=REVISION or src["license"]!=LICENSE or not re.fullmatch(r"[a-f0-9]{64}",sha)
                or label!=digit or x["sample_rate_hz"]!=RATE or x["format"]!=FORMAT
                or len(x["log_bands"])!=STEPS or any(len(frame)!=BANDS or any(type(q) is not int or not 0<=q<=63 for q in frame) for frame in x["log_bands"])):
                raise ValueError(f"Invalid row: {row['id']}")
            if digests.setdefault(sha,split)!=split:
                raise ValueError("Recording leakage across splits")
            seen.add(row["id"])
            groups[speaker,digit]+=1
        if groups!={(speaker,digit):50 for speaker in speakers for digit in range(10)} or meta["rows"]!=sum(groups.values()):
            raise ValueError(f"Incomplete speaker/digit coverage: {split}")
        counts[split]=sum(groups.values())
    return counts

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("import","verify"))
    p.add_argument("--archive",type=Path)
    args=p.parse_args()
    out=ROOT/"data"/"speech"
    print(json.dumps(build(out,args.archive) if args.command=="import" else verify(out),sort_keys=True))

if __name__=="__main__":
    main()
