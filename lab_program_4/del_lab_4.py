# -*- coding: utf-8 -*-


# Required package: pip install -q datasets
import os, re, time, random, collections
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import torch, torch.nn as nn, torch.nn.functional as F
from datasets import load_dataset

device = 'cuda' if torch.cuda.is_available() else 'cpu'
use_amp = device == 'cuda'
print("Device:", device, "| mixed precision:", use_amp)

# ---------------- configuration ----------------
MAXLEN, WCH   = 64, 16            # max tokens per text, max characters per token
VOCAB         = 30000             # word vocabulary size
EPOCHS, BS, LR = 5, 256, 2e-3
SEEDS         = (0, 1, 2)         # every model is trained with each seed -> mean +- std
NOISE_LEVELS  = [0.0, 0.05, 0.10, 0.20]   # fraction of words corrupted at test time
WORD_DROP     = 0.10              # train-time word -> <unk> dropout (all word models)
N_TRAIN       = None              # set e.g. 20000 for a quick smoke test
os.makedirs('results', exist_ok=True)

def seed_all(s=0):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
def amp_ctx(): return torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp)
seed_all(0)

"""Load AG News"""

def load_agnews():
    for name in ["fancyzhx/ag_news", "ag_news"]:
        try:
            ds = load_dataset(name)
            return (ds['train']['text'], ds['train']['label'], ds['test']['text'], ds['test']['label'])
        except Exception as e:
            print("load failed for", name, "->", type(e).__name__)
    # fallback: CSV mirror (columns: class 1-4, title, description)
    base = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/"
    rd = lambda f: pd.read_csv(base + f, header=None, names=['y', 't', 'd'])
    tr, te = rd('train.csv'), rd('test.csv')
    mk = lambda d: ((d.t + " " + d.d).tolist(), (d.y - 1).tolist())
    (a, b), (c, d_) = mk(tr), mk(te)
    return a, b, c, d_

all_text, all_y, te_text, te_y = load_agnews()
class_names = ['World', 'Sports', 'Business', 'Sci/Tech']
all_y, te_y = np.array(all_y), np.array(te_y)

perm = np.random.RandomState(0).permutation(len(all_text))
n_val = 12000
va_i, tr_i = perm[:n_val], perm[n_val:]
if N_TRAIN: tr_i = tr_i[:N_TRAIN]
tr_text, tr_y = [all_text[i] for i in tr_i], all_y[tr_i]
va_text, va_y = [all_text[i] for i in va_i], all_y[va_i]
print(f"train {len(tr_text)} | val {len(va_text)} | test {len(te_text)}")
print("class balance (train):", np.bincount(tr_y).tolist())
print("example:", tr_text[0][:150], "->", class_names[tr_y[0]])

"""Tokenisation, vocabulary and typo generator"""

TOKRE = re.compile(r"[a-z0-9]+")
LET = "abcdefghijklmnopqrstuvwxyz"

# ---- token table: every distinct string gets an id; the char matrix is built from it ----
tok2idx, tok_list = {'<pad>': 0}, ['<pad>']
def encode(texts):
    out = np.zeros((len(texts), MAXLEN), dtype=np.int64)
    for i, t in enumerate(texts):
        for j, w in enumerate(TOKRE.findall(t.lower())[:MAXLEN]):
            k = tok2idx.get(w)
            if k is None: k = len(tok_list); tok2idx[w] = k; tok_list.append(w)
            out[i, j] = k
    return out

# ---- typo generator: swap / delete / insert / substitute one character ----
def typo(w, rng):
    if len(w) < 3: return w
    op = int(rng.integers(4)); i = int(rng.integers(0, len(w) - 1))
    if op == 0: return w[:i] + w[i+1] + w[i] + w[i+2:]          # swap neighbours
    if op == 1: return w[:i] + w[i+1:]                            # delete
    if op == 2: return w[:i] + LET[int(rng.integers(26))] + w[i:]   # insert
    return w[:i] + LET[int(rng.integers(26))] + w[i+1:]          # substitute

def add_noise(texts, p, seed):
    rng = np.random.default_rng(seed)
    return [" ".join(typo(w, rng) if rng.random() < p else w
                     for w in TOKRE.findall(t.lower())[:MAXLEN]) for t in texts]

print("typo demo:", add_noise(["government announces new economic policy for technology companies"], 0.5, 1)[0])

# ---- encode clean splits, then build the word vocabulary from TRAIN only ----
Xtr_c, Xva_c, Xte_c = encode(tr_text), encode(va_text), encode(te_text)
cnt = np.bincount(Xtr_c.ravel(), minlength=len(tok_list)); cnt[0] = 0
top = np.argsort(-cnt)[:VOCAB]; top = top[cnt[top] >= 2]          # keep words seen >= 2 times
tok2word_np = np.ones(len(tok_list), dtype=np.int64)               # 1 = <unk>
tok2word_np[0] = 0                                                 # 0 = <pad>
tok2word_np[top] = np.arange(2, 2 + len(top))
NW = 2 + len(top)
print("word vocab size:", NW, "| distinct tokens so far:", len(tok_list))

# ---- noisy copies: test at several typo rates + one noisy copy of train for typo-augmented training ----
Xte_noisy = {p: (Xte_c if p == 0 else encode(add_noise(te_text, p, seed=1000 + int(p * 100)))) for p in NOISE_LEVELS}
Xtr_n = encode(add_noise(tr_text, 0.10, seed=7))

# ---- finalise tables (after ALL encoding so every token has a row) ----
CH = {c: i + 2 for i, c in enumerate("abcdefghijklmnopqrstuvwxyz0123456789")}   # 0 pad, 1 unk
NC = 2 + len(CH)
tok2word_np = np.concatenate([tok2word_np, np.ones(len(tok_list) - len(tok2word_np), dtype=np.int64)])
tok2char_np = np.zeros((len(tok_list), WCH), dtype=np.uint8)
for k, w in enumerate(tok_list[1:], start=1):
    tok2char_np[k, :min(len(w), WCH)] = [CH.get(c, 1) for c in w[:WCH]]
unk_rate = lambda X: ((tok2word_np[X] == 1) & (X > 0)).sum() / (X > 0).sum()
print("UNK rate  clean test: %.3f | 10%% typos: %.3f | 20%% typos: %.3f" % (unk_rate(Xte_c), unk_rate(Xte_noisy[0.10]), unk_rate(Xte_noisy[0.20])))

"""Move data to GPU"""

# ---- move everything to the device ----
TOK2WORD = torch.tensor(tok2word_np, device=device)
TOK2CHAR = torch.tensor(tok2char_np, device=device)                 # uint8
T = lambda a: torch.tensor(a, device=device)
Xtr, ytr, Xva, yva = T(Xtr_c), T(tr_y), T(Xva_c), T(va_y)
Xtr_noisy = T(Xtr_n)
TEST = {p: (T(X), T(te_y)) for p, X in Xte_noisy.items()}

def make_batch(idx, need_char, train=False):
    mask = idx > 0
    w = TOK2WORD[idx]
    if train and WORD_DROP > 0:                                      # word dropout: force the model to use other cues
        drop = (torch.rand(w.shape, device=w.device) < WORD_DROP) & mask
        w = torch.where(drop, torch.ones_like(w), w)
    ch = TOK2CHAR[idx].long() if need_char else None
    return w, ch, mask
print("tables on device:", tuple(TOK2WORD.shape), tuple(TOK2CHAR.shape))

"""Models and configurations"""

class TextNet(nn.Module):
    """arch='mean': masked mean of embeddings -> linear.   arch='cnn': multi-kernel 1D CNN -> global max-pool -> linear.
    use_word / use_char select the token representation; fusion in {'concat','gate'} merges them.
    Gate:  g = sigmoid(W[w;c]),  x = g * w + (1 - g) * P(c)."""
    def __init__(s, arch='cnn', use_word=True, use_char=False, fusion='concat', kernels=(2, 3, 4, 5),
                 nf=100, ed=128, cd=32, cf=96, drop=0.5, ncls=4):
        super().__init__()
        s.arch, s.use_word, s.use_char, s.fusion = arch, use_word, use_char, fusion
        D = 0
        if use_word: s.wemb = nn.Embedding(NW, ed, padding_idx=0); D += ed
        if use_char:
            s.cemb = nn.Embedding(NC, cd, padding_idx=0)
            s.cconv = nn.Conv1d(cd, cf, 3, padding=1)                # char-level CNN -> one vector per token
            if use_word and fusion == 'gate':
                s.cproj = nn.Linear(cf, ed); s.gate = nn.Linear(ed + cf, ed)
            else: D += cf
        if arch == 'cnn':
            s.convs = nn.ModuleList([nn.Conv1d(D, nf, k, padding='same') for k in kernels]); out = nf * len(kernels)
        else: out = D
        s.drop, s.fc = nn.Dropout(drop), nn.Linear(out, ncls); s.last_gate = None

    def tokens(s, w, ch):
        if s.use_word: we = s.wemb(w)
        if s.use_char:
            B, L, W = ch.shape
            ce = F.relu(s.cconv(s.cemb(ch.view(B * L, W)).transpose(1, 2))).max(2)[0].view(B, L, -1)
        if s.use_word and s.use_char and s.fusion == 'gate':
            g = torch.sigmoid(s.gate(torch.cat([we, ce], -1))); s.last_gate = g.detach()
            return g * we + (1 - g) * torch.tanh(s.cproj(ce))
        if s.use_word and s.use_char: return torch.cat([we, ce], -1)
        return we if s.use_word else ce

    def forward(s, w, ch, mask):
        x = s.tokens(w, ch) * mask.unsqueeze(-1)
        if s.arch == 'mean':
            pooled = x.sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        else:
            xt = x.transpose(1, 2)
            pooled = torch.cat([F.relu(c(xt)).masked_fill(~mask[:, None, :], 0).max(2)[0] for c in s.convs], 1)
        return s.fc(s.drop(pooled))

nparams = lambda m: sum(p.numel() for p in m.parameters())

CONFIGS = {   # id -> (display name, model kwargs, typo-augmented training?)
    'A': ('A Mean-pool baseline',        dict(arch='mean'), False),
    'B': ('B CNN k=(3)',                 dict(arch='cnn', kernels=(3,)), False),
    'C': ('C CNN k=(2,3,4,5)',           dict(arch='cnn'), False),
    'D': ('D Char-only CNN',             dict(arch='cnn', use_word=False, use_char=True), False),
    'E': ('E Word+Char concat',          dict(arch='cnn', use_char=True, fusion='concat'), False),
    'F': ('F Word+Char gated',           dict(arch='cnn', use_char=True, fusion='gate'), False),
    'G': ('G Gated + typo-aug training', dict(arch='cnn', use_char=True, fusion='gate'), True),
}
for k, (n, kw, aug) in CONFIGS.items(): print(f"{n:32s} params: {nparams(TextNet(**kw)):,}")

"""Training and evaluation functions"""

@torch.no_grad()
def evaluate(model, X, y, bs=1000, return_pred=False):
    model.eval(); L = A = 0.; preds = []
    for i in range(0, len(X), bs):
        w, ch, mask = make_batch(X[i:i+bs], model.use_char)
        with amp_ctx(): out = model(w, ch, mask)
        L += F.cross_entropy(out.float(), y[i:i+bs], reduction='sum').item()
        A += (out.argmax(1) == y[i:i+bs]).sum().item(); preds.append(out.argmax(1))
    r = (L / len(X), A / len(X))
    return r + (torch.cat(preds).cpu().numpy(),) if return_pred else r

def train_model(kw, typo_aug, seed, epochs=EPOCHS, verbose=False):
    seed_all(seed); model = TextNet(**kw).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    n = len(Xtr); best = (-1, None); hist = []; t0 = time.time()
    for ep in range(epochs):
        model.train()
        # typo-aug: each sample is drawn from the clean OR the noisy copy (same number of steps as clean training)
        Xe = torch.where((torch.rand(n, device=device) < 0.5)[:, None], Xtr_noisy, Xtr) if typo_aug else Xtr
        p = torch.randperm(n, device=device); tl = torch.zeros((), device=device)
        for i in range(0, n, BS):
            b = p[i:i+BS]; w, ch, mask = make_batch(Xe[b], model.use_char, train=True)
            with amp_ctx(): loss = F.cross_entropy(model(w, ch, mask), ytr[b])
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tl += loss.detach() * len(b)
        sched.step(); vl, va = evaluate(model, Xva, yva); hist.append((tl.item() / n, vl, va))
        if va > best[0]: best = (va, {k: v.clone() for k, v in model.state_dict().items()})   # keep best-val checkpoint
        if verbose: print(f"  ep {ep+1}/{epochs} | train loss {tl.item()/n:.3f} | val loss {vl:.3f} acc {va:.4f}")
    model.load_state_dict(best[1]); return model, hist, time.time() - t0

"""Sanity check (short run, about 1 minute)"""

m, h, t = train_model(CONFIGS['F'][1], False, seed=0, epochs=3, verbose=True)
print("clean test acc:", round(evaluate(m, *TEST[0.0])[1], 4), "| time %.0fs" % t)

"""Full ablation (the long run)"""

rows, trained, histories = [], {}, {}
for key, (name, kw, aug) in CONFIGS.items():
    for seed in SEEDS:
        model, hist, t = train_model(kw, aug, seed)
        row = dict(ID=key, Model=name, Seed=seed, Params=nparams(model), Val=evaluate(model, Xva, yva)[1], Time_s=round(t))
        for p in NOISE_LEVELS: row[f"Test_typo{int(p*100)}"] = evaluate(model, *TEST[p])[1]
        rows.append(row); trained[(key, seed)] = model; histories[(key, seed)] = hist
        print(f"{name:32s} seed {seed} | val {row['Val']:.4f} | clean {row['Test_typo0']:.4f} | 10% typos {row['Test_typo10']:.4f} | {t:.0f}s")
raw = pd.DataFrame(rows); raw.to_csv('results/ablation_raw.csv', index=False)

"""Summary table"""

cols = [f"Test_typo{int(p*100)}" for p in NOISE_LEVELS]
g = raw.groupby(['ID', 'Model'])
mean, std = g[cols + ['Val']].mean() * 100, g[cols + ['Val']].std() * 100
summary = pd.DataFrame({'Params': g['Params'].first(), 'Time_s': g['Time_s'].mean().round()})
for c in cols: summary[c.replace('Test_typo', 'Test acc @ typo ') + '%'] = [f"{m:.2f} ± {s:.2f}" for m, s in zip(mean[c], std[c])]
summary['Drop 0→20% typos'] = (mean['Test_typo0'] - mean['Test_typo20']).round(2)
summary = summary.reset_index().drop(columns='ID'); summary.to_csv('results/ablation_summary.csv', index=False)
print(summary.to_string(index=False))

"""Plots"""

names = [v[0] for v in CONFIGS.values()]
fig, ax = plt.subplots(1, 2, figsize=(15, 4.8))
x = np.arange(len(names)); w = 0.2
for j, c in enumerate(cols):
    ax[0].bar(x + (j - 1.5) * w, [mean.loc[(k, n), c] for k, n in zip(CONFIGS, names)],
              w, yerr=[std.loc[(k, n), c] for k, n in zip(CONFIGS, names)], capsize=2, label=f"{int(NOISE_LEVELS[j]*100)}% typos")
ax[0].set_xticks(x); ax[0].set_xticklabels([n.split(' ')[0] for n in names]); ax[0].set_ylim(60, 95)
ax[0].set_ylabel('Test accuracy (%)'); ax[0].set_title('Test accuracy by model and typo rate (mean ± std over seeds)'); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3, axis='y')
for k, n in zip(CONFIGS, names):
    ax[1].errorbar([p * 100 for p in NOISE_LEVELS], [mean.loc[(k, n), c] for c in cols], yerr=[std.loc[(k, n), c] for c in cols], marker='o', capsize=2, label=n)
ax[1].set_xlabel('% of words corrupted at test time'); ax[1].set_ylabel('Test accuracy (%)'); ax[1].set_title('Robustness to spelling errors'); ax[1].legend(fontsize=7); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig('results/ablation_robustness.png', dpi=150); plt.show()

# training curves (seed 0)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for k, n in zip(CONFIGS, names):
    h = np.array(histories[(k, SEEDS[0])]); ax[0].plot(range(1, len(h)+1), h[:, 0], label=n); ax[1].plot(range(1, len(h)+1), h[:, 2], label=n)
ax[0].set_title('Training loss'); ax[1].set_title('Validation accuracy')
for a in ax: a.set_xlabel('Epoch'); a.grid(alpha=.3); a.legend(fontsize=7)
plt.tight_layout(); plt.savefig('results/training_curves.png', dpi=150); plt.show()

"""Auto-summary of the ablation"""

# (a) Does the gate rely less on the word vector when the word is unknown (typo'd)?
gm = trained[('F', SEEDS[0])]; Xn, _ = TEST[0.10]; vals_known, vals_unk = [], []
gm.eval()
with torch.no_grad():
    for i in range(0, len(Xn), 1000):
        w, ch, mask = make_batch(Xn[i:i+1000], True)
        with amp_ctx(): gm(w, ch, mask)
        gtok = gm.last_gate.float().mean(-1)                           # average gate per token (1 = trust word vector)
        vals_known.append(gtok[mask & (w != 1)].cpu()); vals_unk.append(gtok[mask & (w == 1)].cpu())
gk, gu = torch.cat(vals_known).mean().item(), torch.cat(vals_unk).mean().item()
print(f"mean gate on KNOWN words: {gk:.3f} | on <unk> (typo'd / rare) words: {gu:.3f}  (lower = leans on characters)")

# (b) confusion matrices: baseline vs best model, 10% typo test set
def confusion(model, X, y):
    pr = evaluate(model, X, y, return_pred=True)[2]; M = np.zeros((4, 4), int); np.add.at(M, (y.cpu().numpy(), pr), 1); return M
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for a, (k, ttl) in zip(ax, [('A', 'A Mean-pool baseline'), ('G', 'G Gated + typo-aug')]):
    M = confusion(trained[(k, SEEDS[0])], *TEST[0.10]); a.imshow(M, cmap='Blues')
    for i in range(4):
        for j in range(4): a.text(j, i, M[i, j], ha='center', va='center', fontsize=8, color='white' if M[i, j] > M.max() / 2 else 'black')
    a.set_xticks(range(4)); a.set_yticks(range(4)); a.set_xticklabels(class_names, rotation=30, fontsize=8); a.set_yticklabels(class_names, fontsize=8)
    a.set_title(f"{ttl} (10% typos)"); a.set_xlabel('Predicted'); a.set_ylabel('True')
plt.tight_layout(); plt.savefig('results/confusion_matrices.png', dpi=150); plt.show()

# (c) which pair of classes is confused most by the CNN on clean data?
M = confusion(trained[('C', SEEDS[0])], *TEST[0.0]); np.fill_diagonal(M, 0)
i, j = np.unravel_index(M.argmax(), M.shape); print(f"Most common error of model C (clean): true {class_names[i]} -> predicted {class_names[j]} ({M[i, j]} cases)")

"""Auto-summary of the ablation"""

m0, m20 = mean['Test_typo0'], mean['Test_typo20']; nm = dict(zip(CONFIGS, names))
get = lambda k, s: s.loc[(k, nm[k])]
print(f"Baseline (A): clean {get('A', m0):.2f}% | 20% typos {get('A', m20):.2f}%")
print(f"Multi-kernel gain over single kernel (C vs B), clean: {get('C', m0) - get('B', m0):+.2f} pts")
print(f"CNN vs mean-pool (C vs A), clean: {get('C', m0) - get('A', m0):+.2f} pts")
print(f"Char fusion vs word-only (F vs C): clean {get('F', m0) - get('C', m0):+.2f} | 20% typos {get('F', m20) - get('C', m20):+.2f} pts")
print(f"Concat vs gated (E vs F): clean {get('E', m0) - get('F', m0):+.2f} | 20% typos {get('E', m20) - get('F', m20):+.2f} pts")
print(f"Typo-aug training on top of gated (G vs F): clean {get('G', m0) - get('F', m0):+.2f} | 20% typos {get('G', m20) - get('F', m20):+.2f} pts")
print(f"Char-only (D) vs word-only (C): clean {get('D', m0) - get('C', m0):+.2f} | 20% typos {get('D', m20) - get('C', m20):+.2f} pts")