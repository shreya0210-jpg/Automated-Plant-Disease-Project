import timm, torch
from torchvision import transforms as T
MEAN, STD = [0.485,0.456,0.406], [0.229,0.224,0.225]
EVAL_TF = T.Compose([T.Resize((224,224)), T.ToTensor(), T.Normalize(MEAN,STD)])  # ToTensor scales to 0-1
AUG_TF = T.Compose([T.RandomAffine(30, scale=(0.85,1.2)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                    T.ColorJitter(brightness=0.3, contrast=0.2), EVAL_TF])

def build(n, weights=None):
    m = timm.create_model("efficientnet_b0", num_classes=n)
    if weights:
        sd = torch.load(weights, map_location="cpu", weights_only=False)  # legacy-format file: only use the official timm release
        sd = {k:v for k,v in sd.items() if not k.startswith("classifier")}
        missing = m.load_state_dict(sd, strict=False).missing_keys
        assert all(k.startswith("classifier") for k in missing), missing
    return m

def stem(m, x):   # frozen part
    x = m.bn1(m.conv_stem(x))
    for b in list(m.blocks)[:6]: x = b(x)
    return x

def tail_features(m, x):   # fine-tuned part, keeps spatial map for Grad-CAM
    return m.bn2(m.conv_head(m.blocks[6](x)))

def load(path):
    ck = torch.load(path, map_location="cpu")
    m = build(len(ck["classes"])); m.load_state_dict(ck["state"]); m.eval()
    return m, ck["classes"]

def gradcam(m, x):
    with torch.no_grad(): a = tail_features(m, stem(m, x))
    a.requires_grad_(True)
    logits = m.classifier(m.global_pool(a))
    p = logits.softmax(1)[0]; i = int(p.argmax())
    g = torch.autograd.grad(logits[0,i], a)[0]
    cam = (g.mean((2,3), keepdim=True)*a).sum(1, keepdim=True).relu()
    cam = torch.nn.functional.interpolate(cam, (224,224), mode="bilinear")[0,0].detach()
    return p.detach(), (cam/(cam.max()+1e-8)).numpy()
