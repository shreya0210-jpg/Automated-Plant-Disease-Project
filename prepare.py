"""Leaf-grouped 70/15/15 split -> outputs/splits.json.  usage: python src/prepare.py <PlantVillage repo>"""
import sys, json, random, os
from pathlib import Path
root = Path(sys.argv[1]); lm = json.load(open(root/"leaf-map.json")); random.seed(42)
classes = sorted(os.listdir(root/"raw/color")); out = {"train":[], "val":[], "test":[]}
for c, name in enumerate(classes):
    groups = {}
    for f in sorted((root/"raw/color"/name).iterdir()):
        key = f.stem.split("___")[-1].lower().strip()
        ids = [v for v in lm.get(key, []) if v.startswith(name+":::")]
        groups.setdefault(ids[0] if ids else f.name, []).append(str(f.resolve()))
    g = list(groups.values()); random.shuffle(g); total = sum(map(len,g)); done = 0
    for files in g:
        s = "train" if done < .70*total else "val" if done < .85*total else "test"
        out[s] += [(f,c) for f in files]; done += len(files)
for s, cap in (("train",400), ("val",60)):   # cap for CPU-only training; test stays complete
    by = {}
    for f,c in out[s]: by.setdefault(c,[]).append((f,c))
    out[s] = [x for v in by.values() for x in random.sample(v, min(cap,len(v)))]
json.dump({"classes":classes, **out}, open("outputs/splits.json","w"))
print({k:len(v) for k,v in out.items()})
