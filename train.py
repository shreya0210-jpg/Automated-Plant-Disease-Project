"""Cache frozen-stem features (resumable), then fine-tune the last stage + classifier."""
import json, os, sys, time, numpy as np, torch
from PIL import Image
from common import *
torch.manual_seed(42)
S = json.load(open("outputs/splits.json")); n = len(S["classes"])
m = build(n, sys.argv[1]).eval(); os.makedirs("cache", exist_ok=True); t0 = time.time()
for split in ("train","val"):
    tf = AUG_TF if split=="train" else EVAL_TF; items = S[split]
    for i in range(0, len(items), 1024):
        p = f"cache/{split}_{i:06d}.pt"
        if os.path.exists(p): continue
        if time.time()-t0 > 230: print("paused at", split, i, "- run again"); sys.exit()
        part = items[i:i+1024]; feats = []
        with torch.no_grad():
            for j in range(0, len(part), 32):
                x = torch.stack([tf(Image.open(f).convert("RGB")) for f,_ in part[j:j+32]])
                feats.append(stem(m,x).half())
        torch.save((torch.cat(feats), torch.tensor([c for _,c in part])), p)
def cached(split):
    d = [torch.load(f"cache/{f}") for f in sorted(os.listdir("cache")) if f.startswith(split)]
    return torch.cat([a for a,_ in d]), torch.cat([b for _,b in d])
X,y = cached("train"); Xv,yv = cached("val")
params = [p for mod in (m.blocks[6], m.conv_head, m.bn2, m.classifier) for p in mod.parameters()]
opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-2)
EPOCHS = 4; sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=EPOCHS*((len(y)+127)//128))
fwd = lambda x: m.classifier(m.global_pool(tail_features(m, x.float())))
best = 0; hist = []
for ep in range(EPOCHS):
    for mod in (m.blocks[6], m.bn2, m.classifier): mod.train()
    loss_sum = 0
    for b in torch.randperm(len(y)).split(128):
        loss = torch.nn.functional.cross_entropy(fwd(X[b]), y[b], label_smoothing=0.05)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step(); loss_sum += loss.item()*len(b)
    m.eval()
    with torch.no_grad(): acc = (torch.cat([fwd(b).argmax(1) for b in Xv.split(128)])==yv).float().mean().item()
    hist.append({"epoch":ep+1, "loss":loss_sum/len(y), "val_acc":acc}); print(hist[-1], flush=True)
    if acc > best: best = acc; torch.save({"state":m.state_dict(), "classes":S["classes"]}, "models/efficientnet_b0_plant.pt")
    json.dump(hist, open("outputs/history.json","w"))
