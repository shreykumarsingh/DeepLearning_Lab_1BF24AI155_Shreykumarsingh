# -*- coding: utf-8 -*-
# Required package: pip install -q datasets

import numpy as np, matplotlib.pyplot as plt, pandas as pd, time
import torch, torch.nn as nn, torch.nn.functional as F
from torchvision import models
from datasets import load_dataset

device = 'cuda' if torch.cuda.is_available() else 'cpu'
use_amp = device == 'cuda'
print("Device:", device, "| mixed precision:", use_amp)

def seed_all(s=0):
    torch.manual_seed(s); np.random.seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
def amp_ctx(): return torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp)
seed_all(0)

"""### Conclusion: Setup
The notebook runs on a GPU (CUDA) with mixed precision enabled. This speeds up training and reduces memory use. A fixed seed (0) is set so results are reproducible.
"""

try:    ds = load_dataset("uoft-cs/cifar10")
except Exception: ds = load_dataset("cifar10")
img_key = [k for k, v in ds['train'].features.items() if v.__class__.__name__ == 'Image'][0]
class_names = ds['train'].features['label'].names

def to_u8(split):
    X = np.stack([np.array(im) for im in ds[split][img_key]]).transpose(0, 3, 1, 2)
    return torch.tensor(np.ascontiguousarray(X), dtype=torch.uint8), torch.tensor(ds[split]['label'])

Xall, yall = to_u8('train'); Xte, yte = to_u8('test')
perm = torch.randperm(50000, generator=torch.Generator().manual_seed(0))
tr_i, va_i = perm[:45000], perm[45000:]
Xtr, ytr = Xall[tr_i].to(device), yall[tr_i].to(device)      # images stay uint8 on the GPU
Xva, yva = Xall[va_i].to(device), yall[va_i].to(device)
Xte, yte = Xte.to(device), yte.to(device)
print(Xtr.shape, Xva.shape, Xte.shape)

def ms(mean, std): return (torch.tensor(mean, device=device).view(1, 3, 1, 1), torch.tensor(std, device=device).view(1, 3, 1, 1))
CIFAR_MS = ms((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
IMNET_MS = ms((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

def augment(x, max_shift=4):
    """Per-sample random horizontal flip + random shift (+-4 px, reflect padding). x: (B,3,H,W) in [0,1]."""
    B, _, H, W = x.shape
    flip = 1 - 2 * (torch.rand(B, device=x.device) < 0.5).float()
    tx = torch.randint(-max_shift, max_shift + 1, (B,), device=x.device).float() / (W / 2)
    ty = torch.randint(-max_shift, max_shift + 1, (B,), device=x.device).float() / (H / 2)
    theta = torch.zeros(B, 2, 3, device=x.device)
    theta[:, 0, 0] = flip; theta[:, 1, 1] = 1; theta[:, 0, 2] = tx; theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode='bilinear', padding_mode='reflection', align_corners=False)

def prep(xu8, ms_, aug=False, size=None):
    x = xu8.float() / 255.
    if aug: x = augment(x)
    if size: x = F.interpolate(x, size=size, mode='bilinear', align_corners=False)
    return (x - ms_[0]) / ms_[1]

# ---- Part A: augmentation examples (original + 5 random augmentations) ----
fig, ax = plt.subplots(4, 6, figsize=(10, 7))
for r, i in enumerate([0, 1, 2, 3]):
    x = Xtr[i:i+1].float() / 255.
    ax[r, 0].imshow(x[0].permute(1, 2, 0).cpu()); ax[r, 0].set_title(f"Original\n{class_names[ytr[i]]}", fontsize=8)
    for c in range(1, 6):
        ax[r, c].imshow(augment(x)[0].permute(1, 2, 0).cpu()); ax[r, c].set_title(f"Aug {c}", fontsize=8)
for a in ax.ravel(): a.axis('off')
plt.tight_layout(); plt.savefig('A_augmentation_samples.png', dpi=150); plt.show()

"""### Conclusion: Data and Augmentation
CIFAR-10 was split into 45,000 training, 5,000 validation and 10,000 test images. The images are kept on the GPU as uint8 to make training fast. The augmentation (random horizontal flip and a ±4 px shift with reflection padding) produces realistic variations of each image without changing its class. This increases the effective data diversity and acts as a regulariser against overfitting.
"""

def conv_bn_relu(cin, cout, k, bn):
    layers = [nn.Conv2d(cin, cout, k, padding=k // 2, bias=not bn)]
    if bn: layers.append(nn.BatchNorm2d(cout))
    return nn.Sequential(*layers, nn.ReLU())

class Block(nn.Module):
    """Two 3x3 convs. res=True adds the identity skip:  out = ReLU(F(x) + x)."""
    def __init__(self, c, res=False, bn=True):
        super().__init__()
        self.res = res
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=not bn); self.b1 = nn.BatchNorm2d(c) if bn else nn.Identity()
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=not bn); self.b2 = nn.BatchNorm2d(c) if bn else nn.Identity()
    def forward(self, x):
        out = F.relu(self.b1(self.c1(x)))
        out = self.b2(self.c2(out))
        if self.res: out = out + x
        return F.relu(out)

class Net(nn.Module):
    """stem -> n blocks (32ch) -> pool+1x1 -> n blocks (64ch) -> pool+1x1 -> n blocks (128ch) -> GAP -> FC.
    Plain and residual versions have IDENTICAL parameter counts (skips are identity). Conv layers = 6n + 3."""
    def __init__(self, n=3, widths=(32, 64, 128), res=False, bn=True):
        super().__init__()
        mk = lambda c: nn.Sequential(*[Block(c, res, bn) for _ in range(n)])
        self.stem = conv_bn_relu(3, widths[0], 3, bn)
        self.s1 = mk(widths[0])
        self.t1 = nn.Sequential(nn.MaxPool2d(2), conv_bn_relu(widths[0], widths[1], 1, bn))
        self.s2 = mk(widths[1])
        self.t2 = nn.Sequential(nn.MaxPool2d(2), conv_bn_relu(widths[1], widths[2], 1, bn))
        self.s3 = mk(widths[2])
        self.fc = nn.Linear(widths[2], 10)
    def forward(self, x):
        x = self.s3(self.t2(self.s2(self.t1(self.s1(self.stem(x))))))
        return self.fc(x.mean((2, 3)))

nparams = lambda m: sum(p.numel() for p in m.parameters())
print("Params n=3  plain:", nparams(Net(3, res=False)), "| residual:", nparams(Net(3, res=True)))

@torch.no_grad()
def evaluate(model, X, y, ms_=CIFAR_MS, size=None, bs=500):
    model.eval(); L = A = 0.
    for i in range(0, len(X), bs):
        with amp_ctx(): out = model(prep(X[i:i+bs], ms_, size=size))
        L += F.cross_entropy(out.float(), y[i:i+bs], reduction='sum').item()
        A += (out.argmax(1) == y[i:i+bs]).sum().item()
    return L / len(X), A / len(X)

def train_scratch(model, X, y, epochs=10, lr=1e-3, bs=128, aug=True, Xv=None, yv=None, verbose=True):
    Xv = Xva if Xv is None else Xv; yv = yva if yv is None else yv
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    h = dict(tr_loss=[], tr_acc=[], va_loss=[], va_acc=[], gnorm=[]); n = len(X); t0 = time.time()
    for ep in range(epochs):
        model.train(); p = torch.randperm(n, device=device)
        tl = torch.zeros((), device=device); ta = torch.zeros((), device=device); gs = torch.zeros((), device=device); steps = 0
        for i in range(0, n, bs):
            b = p[i:i+bs]; xb = prep(X[b], CIFAR_MS, aug=aug); yb = y[b]
            with amp_ctx(): out = model(xb); loss = F.cross_entropy(out, yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            gs += torch.nan_to_num(model.stem[0].weight.grad.norm(), nan=0., posinf=0.)   # gradient reaching the FIRST layer
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update()
            tl += loss.detach() * len(b); ta += (out.argmax(1) == yb).sum(); steps += 1
        sched.step()
        vl, va = evaluate(model, Xv, yv)
        h['tr_loss'].append(tl.item() / n); h['tr_acc'].append(ta.item() / n)
        h['va_loss'].append(vl); h['va_acc'].append(va); h['gnorm'].append(gs.item() / steps)
        if verbose: print(f"  ep {ep+1:2d}/{epochs} | train loss {tl.item()/n:.3f} acc {ta.item()/n:.3f} | val acc {va:.3f}")
    h['time'] = time.time() - t0
    return h

"""### Conclusion: Model Architecture
The same network is built in two versions: plain and residual. Their parameter counts are identical (1,176,746 for the 21-layer version), because the skip connections are identity mappings and add no weights. Any accuracy difference between them therefore comes from the skip connections alone, not from model size.
"""

EPOCHS_B = 10
models_b, hist_b, rowsB = {}, {}, []
for n in [1, 3, 6]:
    for res in [False, True]:
        name = f"{'Residual' if res else 'Plain'}-{6*n+3}L"
        print(f"\n=== {name} ===")
        seed_all(0); m = Net(n=n, res=res)
        h = train_scratch(m, Xtr, ytr, epochs=EPOCHS_B)
        models_b[name], hist_b[name] = m, h
        rowsB.append(dict(Model=name, ConvLayers=6*n+3, Params=nparams(m), TrainAcc=h['tr_acc'][-1], ValAcc=h['va_acc'][-1],
                          TestAcc=evaluate(m, Xte, yte)[1], FirstLayerGradNorm=h['gnorm'][-1], Time_s=round(h['time'])))
dfB = pd.DataFrame(rowsB).round(4); print("\n", dfB.to_string(index=False)); dfB.to_csv('B_depth_results.csv', index=False)

fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
for name, h in hist_b.items():
    ls = '-' if name.startswith('Residual') else '--'
    ax[0].plot(range(1, EPOCHS_B+1), h['va_acc'], ls, label=name)
    ax[1].plot(range(1, EPOCHS_B+1), h['tr_loss'], ls, label=name)
    ax[2].plot(range(1, EPOCHS_B+1), h['gnorm'], ls, label=name)
ax[0].set_title('Validation accuracy'); ax[1].set_title('Training loss'); ax[2].set_title('Gradient norm at the first conv layer'); ax[2].set_yscale('log')
for a in ax: a.set_xlabel('Epoch'); a.grid(alpha=.3); a.legend(fontsize=7)
plt.tight_layout(); plt.savefig('B_depth_comparison.png', dpi=150); plt.show()

"""### Conclusion: Plain vs Residual at Different Depths

| Model | Params | Test Acc |
|---|---|---|
| Plain-9L | 0.40M | 86.0% |
| Residual-9L | 0.40M | 85.2% |
| Plain-21L | 1.18M | 82.9% |
| Residual-21L | 1.18M | **87.2%** |
| Plain-39L | 2.34M | 65.2% |
| Residual-39L | 2.34M | 85.9% |

- Plain networks get worse as depth increases (86.0% → 82.9% → 65.2%). Plain-39L is underfitting even on training data (63.7%), so this is the degradation problem, an optimisation failure and not overfitting.
- Residual connections fix this with no extra parameters. Residual-39L beats Plain-39L by about 20 points, and Residual-21L is the best model overall.
- At 9 layers, skip connections give no benefit (plain is slightly better). They help only when the network is deep.
- The first-layer gradient norm of Plain-39L was not smaller than the others, so the failure is better explained by hard optimisation than by simple vanishing gradients.
- Training time roughly doubles with each depth step, so Residual-21L gives the best accuracy for its cost.
"""

rowsAb = []
for res in [False, True]:
    kind = 'Residual' if res else 'Plain'
    for label, bn, aug in [('BN + Aug (full)', True, True), ('No BN', False, True), ('No Aug', True, False)]:
        if label.startswith('BN'):
            m, h = models_b[f"{kind}-21L"], hist_b[f"{kind}-21L"]               # reuse the run from Cell 4
        else:
            print(f"\n=== {kind}-21L | {label} ==="); seed_all(0)
            m = Net(n=3, res=res, bn=bn); h = train_scratch(m, Xtr, ytr, epochs=EPOCHS_B, aug=aug)
        rowsAb.append(dict(Model=f"{kind}-21L", Setting=label, TrainAcc=h['tr_acc'][-1], ValAcc=h['va_acc'][-1],
                           TestAcc=evaluate(m, Xte, yte)[1], Gap=h['tr_acc'][-1] - h['va_acc'][-1]))
dfAb = pd.DataFrame(rowsAb).round(4); print("\n", dfAb.to_string(index=False)); dfAb.to_csv('B_bn_aug_results.csv', index=False)

piv = dfAb.pivot(index='Setting', columns='Model', values='TestAcc')
piv.plot(kind='bar', figsize=(7, 4.5), rot=0); plt.ylabel('Test accuracy'); plt.title('Effect of BatchNorm and augmentation (21-layer nets)')
plt.ylim(piv.values.min() - 0.05, piv.values.max() + 0.03); plt.grid(alpha=.3, axis='y')
plt.tight_layout(); plt.savefig('B_bn_aug_ablation.png', dpi=150); plt.show()

"""### Conclusion: Effect of BatchNorm and Augmentation (21-layer nets)

| Model | Setting | Train | Test | Gap |
|---|---|---|---|---|
| Plain-21L | BN + Aug | 84.2% | 82.9% | 0.5 |
| Plain-21L | No BN | 10.0% | 10.0% | – |
| Plain-21L | No Aug | 91.8% | 82.8% | 9.0 |
| Residual-21L | BN + Aug | 89.3% | **87.2%** | 1.6 |
| Residual-21L | No BN | 79.9% | 79.0% | – |
| Residual-21L | No Aug | 98.8% | 85.4% | 11.9 |

- **BatchNorm:** without it, the plain network cannot train at all (loss stuck at 2.303, which is chance level). The residual network still trains but loses about 8 points. Skip connections make training more robust, but BatchNorm is still essential.
- **Augmentation:** removing it makes the network overfit. Train accuracy rises to 98.8% for Residual-21L while test accuracy drops to 85.4%. Augmentation reduces the train/test gap and improves generalisation.
"""

IMG = 224                                                           # ImageNet resolution; CIFAR images are upsampled on the GPU
Xs, ys = Xtr[:5000], ytr[:5000]                                     # 5,000-image training subset (random, from the shuffled split)
Xvs, yvs = Xva[:1000], yva[:1000]
print("Subset class counts:", torch.bincount(ys).tolist())

def train_transfer(unfreeze_from, epochs=6, bs=64):
    """unfreeze_from=19 -> frozen backbone (only the new classifier trains); smaller values also unfreeze features[unfreeze_from:]"""
    seed_all(0)
    m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, 10)); m.to(device)
    for p in m.features.parameters(): p.requires_grad = False
    groups = [dict(params=m.classifier.parameters(), lr=1e-3)]
    if unfreeze_from < 19:
        for p in m.features[unfreeze_from:].parameters(): p.requires_grad = True
        groups.append(dict(params=m.features[unfreeze_from:].parameters(), lr=1e-4))      # small LR for pretrained layers
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    h = dict(tr_loss=[], va_acc=[]); n = len(Xs); t0 = time.time()
    for ep in range(epochs):
        m.train(); m.features[:unfreeze_from].eval()                 # frozen part keeps its ImageNet BatchNorm statistics
        p = torch.randperm(n, device=device); tl = torch.zeros((), device=device)
        for i in range(0, n, bs):
            b = p[i:i+bs]; xb = prep(Xs[b], IMNET_MS, aug=True, size=IMG); yb = ys[b]
            with amp_ctx(): loss = F.cross_entropy(m(xb), yb)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tl += loss.detach() * len(b)
        sched.step(); _, va = evaluate(m, Xvs, yvs, IMNET_MS, IMG, bs=250)
        h['tr_loss'].append(tl.item() / n); h['va_acc'].append(va)
        print(f"  ep {ep+1}/{epochs} | train loss {tl.item()/n:.3f} | val acc {va:.3f}")
    h['time'] = time.time() - t0
    h['trainable'] = sum(p.numel() for p in m.parameters() if p.requires_grad)
    return m, h

cfgs = {'Frozen (head only)': 19, 'Partial FT (last 2 blocks)': 17, 'Partial FT (last 5 blocks)': 14}
tmodels, thist, rowsC = {}, {}, []
for name, u in cfgs.items():
    print(f"\n=== {name} ==="); m, h = train_transfer(u)
    tmodels[name], thist[name] = m, h
    rowsC.append(dict(Config=name, TrainableParams=h['trainable'], ValAcc=h['va_acc'][-1],
                      TestAcc=evaluate(m, Xte, yte, IMNET_MS, IMG, bs=250)[1], Time_s=round(h['time'])))

# Reference: the same 5,000 images, residual CNN trained from scratch (no pretraining)
print("\n=== Scratch residual CNN on the same 5,000 images ==="); seed_all(0)
ref = Net(n=3, res=True); hr = train_scratch(ref, Xs, ys, epochs=30, bs=64, Xv=Xvs, yv=yvs, verbose=False)
rowsC.append(dict(Config='Scratch residual CNN (no pretraining)', TrainableParams=nparams(ref), ValAcc=hr['va_acc'][-1],
                  TestAcc=evaluate(ref, Xte, yte)[1], Time_s=round(hr['time'])))

dfC = pd.DataFrame(rowsC).round(4); print("\n", dfC.to_string(index=False)); dfC.to_csv('C_transfer_results.csv', index=False)

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for name, h in thist.items(): ax[0].plot(range(1, 7), h['va_acc'], marker='o', label=name)
ax[0].set_title('Validation accuracy (1,000 val images)'); ax[0].set_xlabel('Epoch'); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
ax[1].bar(range(len(dfC)), dfC['TestAcc']); ax[1].set_xticks(range(len(dfC))); ax[1].set_xticklabels(['Frozen', 'FT-2', 'FT-5', 'Scratch'])
for i, v in enumerate(dfC['TestAcc']): ax[1].text(i, v + .005, f"{v:.3f}", ha='center', fontsize=8)
ax[1].set_title('Test accuracy (10,000 images)'); ax[1].set_ylim(dfC['TestAcc'].min() - .1, 1); ax[1].grid(alpha=.3, axis='y')
plt.tight_layout(); plt.savefig('C_transfer_results.png', dpi=150); plt.show()

"""### Conclusion: Transfer Learning with MobileNetV2 (5,000 training images)

| Config | Trainable Params | Test Acc |
|---|---|---|
| Frozen (head only) | 12.8k | 83.9% |
| Fine-tune last 2 blocks | 0.90M | 85.7% |
| Fine-tune last 5 blocks | 1.69M | **89.3%** |
| Scratch residual CNN | 1.18M | 75.4% |

- A frozen pretrained backbone with only 12.8k trainable parameters beats the scratch CNN by about 8 points.
- Unfreezing more layers improved accuracy step by step. Fine-tuning the last 5 blocks beat the scratch model by about 14 points.
- Pretrained features from ImageNet transfer well to CIFAR-10, which matters most when labelled data is limited.
- Fine-tuning was also faster (20-23 s) than training from scratch (41 s).
- Note that the scratch CNN uses 32×32 inputs while MobileNetV2 uses upsampled 224×224 inputs, so the comparison is not perfectly like-for-like.
"""

def feature_maps(model, x, layers):
    maps, hs = {}, []
    for nm, l in layers.items():
        hs.append(l.register_forward_hook(lambda mod, i, o, nm=nm: maps.__setitem__(nm, o.detach().float().cpu()[0])))
    model.eval()
    with torch.no_grad(): model(x)
    for h in hs: h.remove()
    return maps

def show_maps(maps, img, title, fname, n=8):
    fig, ax = plt.subplots(len(maps) + 1, n, figsize=(1.5 * n, 1.6 * (len(maps) + 1)))
    ax[0, 0].imshow(img); ax[0, 0].set_title('Input', fontsize=8)
    for a in ax[0]: a.axis('off')
    for r, (nm, f) in enumerate(maps.items(), start=1):
        top = f.mean((1, 2)).topk(n).indices                              # the n most active channels
        for c in range(n):
            ax[r, c].imshow(f[top[c]], cmap='viridis'); ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
        ax[r, 0].set_ylabel(f"{nm}\n{tuple(f.shape)}", fontsize=7)
    plt.suptitle(title); plt.tight_layout(); plt.savefig(fname, dpi=150); plt.show()

k = 3                                                                      # test image index
img32 = (Xte[k].permute(1, 2, 0).cpu().numpy() / 255.)
print("Image class:", class_names[yte[k]])
x32 = prep(Xte[k:k+1], CIFAR_MS)

for kind in ['Residual', 'Plain']:
    m = models_b[f"{kind}-21L"]
    mp = feature_maps(m, x32, {'stem': m.stem, 'stage 1': m.s1, 'stage 2': m.s2, 'stage 3': m.s3})
    show_maps(mp, img32, f"Feature maps: {kind} CNN (21 layers)", f"D_feature_maps_{kind.lower()}.png")

pm = tmodels['Partial FT (last 5 blocks)']
x224 = prep(Xte[k:k+1], IMNET_MS, size=IMG)
img224 = F.interpolate(Xte[k:k+1].float() / 255., size=IMG, mode='bilinear', align_corners=False)[0].permute(1, 2, 0).cpu().numpy()
mp = feature_maps(pm, x224, {'features[0] stem': pm.features[0], 'features[3]': pm.features[3], 'features[7]': pm.features[7],
                             'features[14]': pm.features[14], 'features[18]': pm.features[18]})
show_maps(mp, img224, "Feature maps: fine-tuned MobileNetV2", "D_feature_maps_pretrained.png")

"""### Conclusion: Feature Maps
Feature maps were extracted from the plain, residual and fine-tuned MobileNetV2 models for a test image (airplane). Early layers respond to low-level patterns such as edges and colour, while deeper layers show more abstract, class-related responses.

*(Add your own observation here, for example whether the residual network's deeper stages stay more informative than the plain network's.)*
"""

def grad_cam(model, x, layer):
    """Grad-CAM for the predicted class. Returns (cam in [0,1] at input size, predicted class)."""
    model.eval(); store = {}
    def hook(mod, i, o): o.retain_grad(); store['a'] = o
    h = layer.register_forward_hook(hook)
    x = x.clone().requires_grad_(True)                                    # ensures a graph exists even for a frozen backbone
    out = model(x); pred = out.argmax(1)
    model.zero_grad(set_to_none=True)
    out.gather(1, pred[:, None]).sum().backward()
    h.remove()
    a = store['a']; w = a.grad.mean((2, 3), keepdim=True)                 # channel weights = average gradient
    cam = F.relu((w * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[2:], mode='bilinear', align_corners=False)[:, 0]
    mn = cam.flatten(1).min(1)[0][:, None, None]; mx = cam.flatten(1).max(1)[0][:, None, None]
    return ((cam - mn) / (mx - mn + 1e-8)).detach().cpu().numpy(), pred.cpu().numpy()

sel = [(yte == c).nonzero()[0].item() for c in range(8)]                 # one test image from each of 8 classes
true = yte[sel].cpu().numpy()

# ---- Figure 1: scratch CNNs (plain vs residual), 32x32 input ----
xs = prep(Xte[sel], CIFAR_MS); show32 = Xte[sel].permute(0, 2, 3, 1).cpu().numpy() / 255.
cam_p, pred_p = grad_cam(models_b['Plain-21L'],    xs, models_b['Plain-21L'].s3[-1])
cam_r, pred_r = grad_cam(models_b['Residual-21L'], xs, models_b['Residual-21L'].s3[-1])
fig, ax = plt.subplots(3, 8, figsize=(16, 6.5))
for j in range(8):
    ax[0, j].imshow(show32[j]); ax[0, j].set_title(f"true: {class_names[true[j]]}", fontsize=8)
    for r, (cam, pr, nm) in enumerate([(cam_p, pred_p, 'Plain'), (cam_r, pred_r, 'Residual')], start=1):
        ax[r, j].imshow(show32[j]); ax[r, j].imshow(cam[j], cmap='jet', alpha=0.5)
        ax[r, j].set_title(f"{nm}: {class_names[pr[j]]}", fontsize=8, color='green' if pr[j] == true[j] else 'red')
for a in ax.ravel(): a.axis('off')
plt.suptitle('Grad-CAM: plain vs residual CNN (last block of stage 3)'); plt.tight_layout(); plt.savefig('D_gradcam_scratch.png', dpi=150); plt.show()

# ---- Figure 2: MobileNetV2 frozen vs fine-tuned, 224x224 input ----
xp = prep(Xte[sel], IMNET_MS, size=IMG)
show224 = F.interpolate(Xte[sel].float() / 255., size=IMG, mode='bilinear', align_corners=False).permute(0, 2, 3, 1).cpu().numpy()
fz, ft = tmodels['Frozen (head only)'], tmodels['Partial FT (last 5 blocks)']
cam_f, pred_f = grad_cam(fz, xp, fz.features[18]); cam_t, pred_t = grad_cam(ft, xp, ft.features[18])
fig, ax = plt.subplots(3, 8, figsize=(16, 6.5))
for j in range(8):
    ax[0, j].imshow(show224[j]); ax[0, j].set_title(f"true: {class_names[true[j]]}", fontsize=8)
    for r, (cam, pr, nm) in enumerate([(cam_f, pred_f, 'Frozen'), (cam_t, pred_t, 'Fine-tuned')], start=1):
        ax[r, j].imshow(show224[j]); ax[r, j].imshow(cam[j], cmap='jet', alpha=0.5)
        ax[r, j].set_title(f"{nm}: {class_names[pr[j]]}", fontsize=8, color='green' if pr[j] == true[j] else 'red')
for a in ax.ravel(): a.axis('off')
plt.suptitle('Grad-CAM: MobileNetV2 frozen vs partially fine-tuned (features[18])'); plt.tight_layout(); plt.savefig('D_gradcam_pretrained.png', dpi=150); plt.show()

"""### Conclusion: Grad-CAM
Grad-CAM heatmaps show which image regions drive each model's prediction. They were compared for plain vs residual CNNs, and for frozen vs fine-tuned MobileNetV2.
"""
