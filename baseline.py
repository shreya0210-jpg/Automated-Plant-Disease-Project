"""Small CNN from scratch (64 px), as the comparison baseline."""
import json, random, torch, torch.nn as nn
from PIL import Image
from torchvision import transforms as T
random.seed(0); torch.manual_seed(0)
S = json.load(open("outputs/splits.json")); tf = T.Compose([T.Resize((64,64)), T.ToTensor()])
def data(items): return (torch.stack([tf(Image.open(f).convert("RGB")) for f,_ in items]), torch.tensor([c for _,c in items]))
X,y = data(random.sample(S["train"], 6000)); Xt,yt = data(random.sample(S["test"], 2000))
def block(i,o): return nn.Sequential(nn.Conv2d(i,o,3,padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
m = nn.Sequential(block(3,32), block(32,64), block(64,128), block(128,128), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128,len(S["classes"])))
opt = torch.optim.Adam(m.parameters(), 2e-3)
for ep in range(5):
    m.train()
    for b in torch.randperm(len(y)).split(64):
        x = X[b].flip(-1) if random.random()<.5 else X[b]
        opt.zero_grad(); nn.functional.cross_entropy(m(x), y[b]).backward(); opt.step()
    m.eval()
    with torch.no_grad(): acc = (m(Xt).argmax(1)==yt).float().mean().item()
    print(ep+1, acc, flush=True)
    json.dump({"accuracy":acc, "epochs":ep+1, "train_images":6000, "test_images":2000}, open("outputs/baseline.json","w"))
torch.save(m.state_dict(), "models/baseline_cnn.pt")
