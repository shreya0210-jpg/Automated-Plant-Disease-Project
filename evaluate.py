"""Test metrics, confusion matrix, Grad-CAM samples, latency."""
import json, time, numpy as np, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
from common import *
S = json.load(open("outputs/splits.json")); m, classes = load("models/efficientnet_b0_plant.pt")
import os, sys
t0 = time.time(); pred = json.load(open("outputs/pred.json")) if os.path.exists("outputs/pred.json") else []
with torch.no_grad():
    while len(pred) < len(S["test"]):
        if time.time()-t0 > 200: print("paused at", len(pred), "- run again"); sys.exit()
        x = torch.stack([EVAL_TF(Image.open(f).convert("RGB")) for f,_ in S["test"][len(pred):len(pred)+32]])
        pred += m(x).argmax(1).tolist(); json.dump(pred, open("outputs/pred.json","w"))
true = [c for _,c in S["test"]]
p,r,f,_ = precision_recall_fscore_support(true,pred,average="macro",zero_division=0)
lat = []
for f_,_ in S["test"][:50]:
    t = time.perf_counter(); gradcam(m, EVAL_TF(Image.open(f_).convert("RGB"))[None]); lat.append(1000*(time.perf_counter()-t))
res = {"test_images":len(true), "accuracy":accuracy_score(true,pred), "precision_macro":p, "recall_macro":r, "f1_macro":f,
       "latency_ms_median":float(np.median(lat)), "latency_ms_p95":float(np.percentile(lat,95))}
json.dump(res, open("outputs/metrics.json","w"), indent=1); print(res)
rep = classification_report(true,pred,target_names=classes,digits=3,zero_division=0); open("outputs/classification_report.txt","w").write(rep); print(rep)
cm = confusion_matrix(true,pred); norm = cm/cm.sum(1,keepdims=True)
plt.figure(figsize=(16,14)); plt.imshow(norm,cmap="Blues"); plt.colorbar(shrink=.7)
names = [c.replace("___",": ").replace("_"," ") for c in classes]
plt.xticks(range(len(names)),names,rotation=90,fontsize=8); plt.yticks(range(len(names)),names,fontsize=8)
plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Confusion matrix (row-normalised)"); plt.tight_layout(); plt.savefig("outputs/confusion_matrix.png",dpi=110); plt.close()
picks = [next(f for f,c in S["test"] if classes[c]==n) for n in ("Tomato___Late_blight","Apple___Apple_scab","Corn_(maize)___Common_rust_","Potato___Early_blight")]
fig,ax = plt.subplots(2,4,figsize=(13,7))
for k,f_ in enumerate(picks):
    im = Image.open(f_).convert("RGB").resize((224,224)); probs,cam = gradcam(m, EVAL_TF(im)[None])
    ax[0,k].imshow(im); ax[1,k].imshow(im); ax[1,k].imshow(cam,cmap="jet",alpha=.4)
    ax[1,k].set_title(f"{names[int(probs.argmax())]}\n{probs.max():.1%}",fontsize=9)
    for a in ax[:,k]: a.axis("off")
plt.tight_layout(); plt.savefig("outputs/gradcam_samples.png",dpi=110)
