# -*- coding: utf-8 -*-
# Required package: pip install -q datasets
import os, re, time, random, collections
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import torch, torch.nn as nn, torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence
from datasets import load_dataset

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print("Device:", device)
os.makedirs('results', exist_ok=True)

# ---------------- configuration ----------------
MEM_T       = [10, 20, 40, 80, 160]   # sequence lengths for the memory task
MEM_STEPS   = 2000                    # training steps per (model, T)
SEEDS_MEM   = (0, 1)
SEEDS_SENT  = (0, 1, 2)
SENT_EPOCHS = 5
MAXLEN, VOCAB, BS = 200, 20000, 64    # sentiment: max tokens, vocab size, batch size

def seed_all(s=0):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
nparams = lambda m: sum(p.numel() for p in m.parameters())
seed_all(0)

"""Synthetic memory task and model"""

# Task: a sequence of T random digits (0-9). The label is the FIRST digit, so the network must carry
# information across all T steps. Chance accuracy = 10%.
def mem_batch(B, T):
    x = torch.randint(0, 10, (B, T), device=device)
    return F.one_hot(x, 10).float(), x[:, 0]

class MemNet(nn.Module):
    def __init__(s, cell='LSTM', hidden=64, relu=False, gain=None):
        super().__init__()
        kw = dict(nonlinearity='relu') if (cell == 'RNN' and relu) else {}
        s.rnn = getattr(nn, cell)(10, hidden, batch_first=True, **kw)
        if gain is not None:                                   # control the recurrent weight scale
            for n_, p in s.rnn.named_parameters():
                if 'weight_hh' in n_: nn.init.orthogonal_(p, gain=gain)
        s.fc = nn.Linear(hidden, 10)
    def forward(s, x):
        out, _ = s.rnn(x); return s.fc(out[:, -1])

def train_mem(cell, T, steps=MEM_STEPS, clip=1.0, opt_name='adam', lr=2e-3, seed=0, B=128, **kw):
    """clip=None -> no clipping. Returns accuracy, loss curve, PRE-clip gradient norms, divergence flag."""
    seed_all(seed); m = MemNet(cell, **kw).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=lr) if opt_name == 'adam' else torch.optim.SGD(m.parameters(), lr=lr)
    losses, gnorms, diverged, t0 = [], [], False, time.time()
    for step in range(steps):
        x, y = mem_batch(B, T)
        loss = F.cross_entropy(m(x), y)
        opt.zero_grad(set_to_none=True); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(m.parameters(), clip if clip else float('inf'))
        if not torch.isfinite(loss) or not torch.isfinite(gn): diverged = True; break
        opt.step(); losses.append(loss.item()); gnorms.append(gn.item())
    acc = float('nan')
    if not diverged:
        m.eval()
        with torch.no_grad():
            x, y = mem_batch(4000, T); acc = (m(x).argmax(1) == y).float().mean().item()
    return dict(acc=acc, losses=losses, gnorms=gnorms, diverged=diverged, time=time.time() - t0, params=nparams(m))

for c in ['RNN', 'LSTM', 'GRU']: print(c, "params:", f"{nparams(MemNet(c)):,}")

"""Part A, memory task across sequence lengths"""

def init_lstm_forget_bias(m, v=1.0):
    for n_, p in m.rnn.named_parameters():
        if 'bias_ih' in n_:
            H = p.numel() // 4; p.data[H:2*H].fill_(v)          # forget-gate slice

def train_mem_cur(cell, T_target, seed=0, steps_per_stage=1000, lr=2e-3, B=128, forget_bias=True):
    """Curriculum: train on T = 5, 10, 20, ... up to T_target, keeping the same weights. Same recipe for all cells."""
    seed_all(seed); m = MemNet(cell).to(device)
    if forget_bias and cell == 'LSTM': init_lstm_forget_bias(m)
    opt = torch.optim.Adam(m.parameters(), lr=lr); t0 = time.time()
    stages = [T for T in [5, 10, 20, 40, 80, 160, 320] if T < T_target] + [T_target]
    for T in stages:
        for _ in range(steps_per_stage):
            x, y = mem_batch(B, T); loss = F.cross_entropy(m(x), y)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval()
    with torch.no_grad():
        x, y = mem_batch(4000, T_target); acc = (m(x).argmax(1) == y).float().mean().item()
    return acc, time.time() - t0

rows = []
for cell in ['RNN', 'LSTM', 'GRU']:
    for T in MEM_T:
        for seed in SEEDS_MEM:
            acc, t = train_mem_cur(cell, T, seed=seed)
            rows.append(dict(Cell=cell, T=T, Seed=seed, Acc=acc, Params=nparams(MemNet(cell)), Time_s=round(t, 1)))
            print(f"{cell:5s} T={T:3d} seed {seed} | acc {acc:.3f} | {t:.0f}s")
memdf = pd.DataFrame(rows); memdf.to_csv('results/A_memory_raw.csv', index=False)
tab = memdf.groupby(['Cell', 'T'])['Acc'].agg(['mean', 'std']).unstack(0)
print((tab['mean'] * 100).round(1).to_string())

plt.figure(figsize=(7, 4.5))
for cell in ['RNN', 'LSTM', 'GRU']:
    plt.errorbar(MEM_T, tab['mean'][cell] * 100, yerr=tab['std'][cell].fillna(0) * 100, marker='o', capsize=3, label=cell)
plt.axhline(10, color='gray', ls='--', label='chance'); plt.xscale('log'); plt.xticks(MEM_T, MEM_T)
plt.xlabel('Sequence length T'); plt.ylabel('Accuracy (%)'); plt.title('Memory task (curriculum training)')
plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig('results/A_memory_vs_length.png', dpi=150); plt.show()

"""### Conclusion: Memory Task (recall the first of T random digits; chance = 10%)

Trained with a curriculum (T = 5, 10, 20, … up to the target length), Adam, and gradient clipping at 1.0. Accuracy by sequence length, 2 seeds:

| T | SimpleRNN | LSTM | GRU |
|---|---|---|---|
| 10 | 100% | 100% | 100% |
| 20 | 100% | 100% | 100% |
| 40 | 83.0% (100 / 66.0) | 100% | 100% |
| 80 | 82.5% (100 / 65.1) | 100% | 100% |
| 160 | 82.2% (100 / 64.4) | 100% | 100% |

Parameters (hidden size 64): SimpleRNN 5,514 | GRU 15,242 | LSTM 20,106. Training time at T=160 was about 15 s (RNN), 16 s (GRU) and 16–17 s (LSTM).

- **LSTM and GRU solved the task perfectly at every length up to 160, in both seeds.** The SimpleRNN was reliable only up to T=20. From T=40 on, one seed reached 100% and the other got stuck at about 65%, so the mean of about 82% hides a bimodal outcome: it either learns the memory or only partly does. The gated cells were reliable and the plain RNN was not.
- **The GRU matches the LSTM even though only the LSTM got the forget-gate bias trick.** This shows the advantage comes from gating, not from that initialisation.
- **Training procedure matters as much as cell type.** In the first version of this experiment (no curriculum, 2000 steps from a cold start), all three cells stayed at chance for T ≥ 20, so a failure to learn is not always a failure of memory. Curriculum training, clipping and initialisation decide whether the vanishing-gradient problem can be overcome. With them, even a plain RNN solved T=160 in one seed.
- **Cost:** gating adds about 3–4× the parameters of the SimpleRNN for only about 5–10% more training time.
- **Caveats:** only 2 seeds. The runs for different T share the same early curriculum stages and the same seed, so the T=40, 80 and 160 results for a seed are not independent trials. The partial accuracy of about 65% for the failed RNN seed carries over across lengths for that reason.

Part B, vanishing and exploding gradients
"""

def grad_profile(cell, T=100, H=64, B=64, seed=0, gain=None, relu=False):
    """Norm of dLoss/dh_t at every time step t (loss is computed from the final state only)."""
    seed_all(seed)
    cm = {'RNN': nn.RNNCell(10, H, nonlinearity='relu' if relu else 'tanh'),
          'LSTM': nn.LSTMCell(10, H), 'GRU': nn.GRUCell(10, H)}[cell].to(device)
    if gain is not None: nn.init.orthogonal_(cm.weight_hh, gain=gain)
    fc = nn.Linear(H, 10).to(device)
    x, y = mem_batch(B, T)
    h = torch.zeros(B, H, device=device); c = torch.zeros(B, H, device=device); hs = []
    for t in range(T):
        if cell == 'LSTM': h, c = cm(x[:, t], (h, c))
        else: h = cm(x[:, t], h)
        h.retain_grad(); hs.append(h)
    F.cross_entropy(fc(h), y).backward()
    return np.array([hh.grad.norm(dim=1).mean().item() for hh in hs])      # index 0 = first time step

# --- B1: default init, T=100: how much gradient reaches the first time step? ---
T_ = 100
prof = {c: grad_profile(c, T=T_) for c in ['RNN', 'LSTM', 'GRU']}
print("Gradient norm at t=1 vs t=T (ratio):")
for c, g in prof.items(): print(f"  {c:5s}  g(t=1) = {g[0]:.2e} | g(t=T) = {g[-1]:.2e} | ratio = {g[0]/g[-1]:.2e}")

# --- B2: SimpleRNN (ReLU) with different recurrent weight scales: vanishing -> exploding ---
gains = [0.5, 1.0, 1.5, 2.0]
prof_gain = {g: grad_profile('RNN', T=50, gain=g, relu=True) for g in gains}
print("\nReLU RNN, T=50: ratio g(t=1)/g(t=T):")
for g, p in prof_gain.items(): print(f"  gain {g}: {p[0]/p[-1]:.2e}")

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for c, g in prof.items(): ax[0].semilogy(np.arange(1, T_ + 1), g + 1e-30, label=c)
ax[0].set_title('Gradient norm per time step (default init, T=100)'); ax[0].set_xlabel('Time step t (output at t=T)')
for g, p in prof_gain.items(): ax[1].semilogy(np.arange(1, 51), p + 1e-30, label=f'gain {g}')
ax[1].set_title('ReLU SimpleRNN: recurrent weight scale (T=50)'); ax[1].set_xlabel('Time step t (output at t=T)')
for a in ax: a.set_ylabel('||dL/dh_t||'); a.grid(alpha=.3, which='both'); a.legend()
plt.tight_layout(); plt.savefig('results/B_gradient_profiles.png', dpi=150); plt.show()

"""### Conclusion: Vanishing and Exploding Gradients
At default initialisation the gradient reaching the first of 100 time steps is vanishingly small for all three cells: about 1e-20 of the final-step gradient for LSTM and GRU, and it underflows to exactly 0 in float32 for the SimpleRNN. LSTM and GRU are therefore not protected from vanishing gradients at default initialisation (for example, the LSTM forget gate starts near 0.5, so the signal halves at every step). In the ReLU SimpleRNN the recurrent weight scale controls the behaviour: gain 0.5 and 1.0 vanish (ratio 0 and 2e-9), gain 1.5 is nearly balanced (ratio 1.8), and gain 2.0 explodes (ratio 1.2e7 over 50 steps). The stable region is narrow, which is why plain RNNs are hard to train on long sequences.

Part C, gradient clipping
"""

# Exploding-gradient setting: ReLU SimpleRNN with large recurrent weights, plain SGD (no adaptive scaling).
# Compare: no clipping vs clip_grad_norm 5 vs clip_grad_norm 1.
setup = dict(cell='RNN', T=30, steps=600, opt_name='sgd', lr=0.05, relu=True, gain=1.6)
res = {}
for clip in [None, 5.0, 1.0]:
    for seed in (0, 1, 2):
        res[(clip, seed)] = train_mem(clip=clip, seed=seed, **setup)

rows = []
for clip in [None, 5.0, 1.0]:
    rs = [res[(clip, s)] for s in (0, 1, 2)]
    rows.append({'Clip': 'none' if clip is None else clip,
                 'Diverged runs (of 3)': sum(r['diverged'] for r in rs),
                 'Max grad norm': f"{max([max(r['gnorms']) for r in rs if r['gnorms']] or [float('nan')]):.1f}",
                 'Mean final acc': f"{np.nanmean([r['acc'] for r in rs]):.3f}" if not all(r['diverged'] for r in rs) else 'n/a'})
print(pd.DataFrame(rows).to_string(index=False))

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for clip in [None, 5.0, 1.0]:
    r = res[(clip, 0)]; lab = 'no clip' if clip is None else f'clip {clip}'
    ax[0].semilogy(r['gnorms'], label=lab + (' (diverged)' if r['diverged'] else '')); ax[1].plot(r['losses'], label=lab)
ax[0].set_title('Gradient norm before clipping (seed 0)'); ax[1].set_title('Training loss (seed 0)')
for a in ax: a.set_xlabel('Step'); a.grid(alpha=.3); a.legend()
ax[0].set_ylabel('||grad||'); ax[1].set_ylabel('Cross-entropy')
plt.tight_layout(); plt.savefig('results/C_gradient_clipping.png', dpi=150); plt.show()

"""### Conclusion: Gradient Clipping
With plain SGD on a ReLU SimpleRNN with large recurrent weights, gradient norms reached 7.2e5 and 2 of 3 runs without clipping diverged (NaN). Clipping the global gradient norm prevented all divergence: 0 of 3 runs failed with clip 5 or clip 1. Clipping to 1.0 trained best (mean accuracy 96.6%), while clip 5 trained more slowly (32.3% in the same 600 steps), so the threshold matters. Clipping fixes exploding gradients but does nothing for vanishing gradients. (The maximum pre-clip norm, 369.4, is identical for the two clipped settings because it occurs at the first step, before clipping alters the trajectory.)

Sentiment data (IMDB) with padding
"""

try: ds = load_dataset("stanfordnlp/imdb")
except Exception: ds = load_dataset("imdb")
tr_text, tr_y = ds['train']['text'], np.array(ds['train']['label'])
te_text, te_y = ds['test']['text'], np.array(ds['test']['label'])

TOK = re.compile(r"[a-z0-9']+")
tokenize = lambda t: TOK.findall(t.lower().replace('<br />', ' '))
perm = np.random.RandomState(0).permutation(len(tr_text))
va_i, tr_i = perm[:2500], perm[2500:]
tr_tok = [tokenize(tr_text[i]) for i in tr_i]; va_tok = [tokenize(tr_text[i]) for i in va_i]; te_tok = [tokenize(t) for t in te_text]

cnt = collections.Counter(w for t in tr_tok for w in t)
itos = ['<pad>', '<unk>'] + [w for w, _ in cnt.most_common(VOCAB - 2)]
stoi = {w: i for i, w in enumerate(itos)}

def encode(toks):                                   # POST-padding: pads come after the review
    X = np.zeros((len(toks), MAXLEN), dtype=np.int64); L = np.zeros(len(toks), dtype=np.int64)
    for i, t in enumerate(toks):
        ids = [stoi.get(w, 1) for w in t[:MAXLEN]]; X[i, :len(ids)] = ids; L[i] = max(len(ids), 1)
    return torch.tensor(X), torch.tensor(L)
Xtr, Ltr = encode(tr_tok); Xva, Lva = encode(va_tok); Xte, Lte = encode(te_tok)
ytr, yva, yte = [torch.tensor(a[i] if i is not None else a, dtype=torch.float32) for a, i in [(tr_y, tr_i), (tr_y, va_i), (te_y, None)]]
Xtr_g, Xva_g, Xte_g = Xtr.to(device), Xva.to(device), Xte.to(device)
ytr_g, yva_g, yte_g = ytr.to(device), yva.to(device), yte.to(device)
print(f"train {len(Xtr)} | val {len(Xva)} | test {len(Xte)} | vocab {len(itos)}")
print(f"mean review length {Ltr.float().mean():.0f} tokens | {(Ltr == MAXLEN).float().mean()*100:.0f}% truncated | "
      f"pad share of tensor {(Xtr == 0).float().mean()*100:.0f}%")

"""### Conclusion: Sentiment Classification (IMDB, 25,000 test reviews, 3 seeds)

| Model | Rec. params | Test acc (%) | Time/epoch |
|---|---|---|---|
| SimpleRNN 1L | 29,440 | 73.19 ± 3.09 | 5.0 s |
| LSTM 1L | 117,760 | 84.63 ± 0.83 | 4.8 s |
| GRU 1L | 88,320 | 86.38 ± 0.35 | 4.6 s |
| LSTM 1L (no mask) | 117,760 | 76.10 ± 3.23 | 2.6 s |
| GRU 1L (no mask) | 88,320 | 86.15 ± 0.22 | 1.8 s |
| LSTM 2L stacked | 249,856 | 84.85 ± 0.78 | 7.8 s |
| LSTM 1L bidirectional | 235,520 | 84.38 ± 0.83 | 7.3 s |
| LSTM 2L bidirectional | 630,784 | 85.53 ± 0.93 | 12.6 s |
| GRU 2L bidirectional | 473,088 | **86.79 ± 0.30** | 12.3 s |

- **Cell type:** gated cells far outperform the SimpleRNN (73.2% with high variance). GRU beats LSTM by 1.75 points with 25% fewer parameters, and all three GRU seeds beat all three LSTM seeds.
- **Masking:** removing the padding mask cost the LSTM 8.5 points (84.6% to 76.1%, with high variance), because its final state is computed after many padding tokens. The GRU was unaffected (86.4% vs 86.2%, within noise). Masking is slower (packing overhead): 4.6 s vs 1.8 s per epoch for the GRU, so for this GRU masking costs 2.5× time for no accuracy gain.
- **Depth and direction:** a second layer (+0.23 points) or a backward direction (−0.25 points) did not help the LSTM beyond seed noise (std ≈ 0.8). The 2-layer bidirectional LSTM gained 0.9 points over the 1-layer LSTM at 2.6× the time. The best model overall, the 2-layer bidirectional GRU (86.79%), improves on the 1-layer GRU by only 0.41 points while using 5.4× the recurrent parameters and 2.7× the time.
- **Best trade-off:** a single-layer GRU. Masked it gives 86.4% in 4.6 s per epoch, and unmasked it gives 86.2% in 1.8 s per epoch.
- **Caveats:** only the first 200 tokens are kept (42% of training reviews are truncated), which lowers all accuracies; 3 seeds; embeddings trained from scratch. Many differences between stacked, bidirectional and LSTM variants are within one standard deviation.

Sentiment model (stacked / bidirectional / masked) and training
"""

class SentNet(nn.Module):
    """Embedding -> recurrent stack -> last hidden state(s) -> classifier.
    mask=True : pack_padded_sequence, so the recurrent layers STOP at each review's true length (padding ignored).
    mask=False: the padded tensor is fed directly, so the final state is computed after running through the pad tokens."""
    def __init__(s, cell='LSTM', layers=1, bidir=False, mask=True, ed=100, hidden=128, drop=0.3):
        super().__init__()
        s.cell, s.bidir, s.mask = cell, bidir, mask
        s.emb = nn.Embedding(len(itos), ed, padding_idx=0)
        s.rnn = getattr(nn, cell)(ed, hidden, num_layers=layers, batch_first=True, bidirectional=bidir,
                                  dropout=drop if layers > 1 else 0.0)
        s.drop = nn.Dropout(drop); s.fc = nn.Linear(hidden * (2 if bidir else 1), 1)
    def forward(s, x, lengths):
        e = s.drop(s.emb(x))
        if s.mask: e = pack_padded_sequence(e, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h = s.rnn(e)
        h = h[0] if s.cell == 'LSTM' else h                     # LSTM returns (h_n, c_n)
        h = torch.cat([h[-2], h[-1]], 1) if s.bidir else h[-1]   # last layer; both directions if bidirectional
        return s.fc(s.drop(h)).squeeze(1)

SENT = {   # name -> kwargs
    'SimpleRNN 1L':            dict(cell='RNN'),
    'LSTM 1L':                 dict(cell='LSTM'),
    'GRU 1L':                  dict(cell='GRU'),
    'LSTM 1L (no mask)':       dict(cell='LSTM', mask=False),
    'GRU 1L (no mask)':        dict(cell='GRU', mask=False),
    'LSTM 2L stacked':         dict(cell='LSTM', layers=2),
    'LSTM 1L bidirectional':   dict(cell='LSTM', bidir=True),
    'LSTM 2L bidirectional':   dict(cell='LSTM', layers=2, bidir=True),
    'GRU 2L bidirectional':    dict(cell='GRU', layers=2, bidir=True),
}
for n, kw in SENT.items():
    m = SentNet(**kw); print(f"{n:26s} total {nparams(m):>9,} | recurrent part {nparams(m.rnn):>8,}")

@torch.no_grad()
def eval_sent(model, X, L, y, bs=500):
    model.eval(); loss = acc = 0.
    for i in range(0, len(X), bs):
        out = model(X[i:i+bs], L[i:i+bs])
        loss += F.binary_cross_entropy_with_logits(out, y[i:i+bs], reduction='sum').item()
        acc += ((out > 0).float() == y[i:i+bs]).sum().item()
    return loss / len(X), acc / len(X)

def train_sent(kw, seed, epochs=SENT_EPOCHS, lr=2e-3, clip=1.0):
    seed_all(seed); model = SentNet(**kw).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr); n = len(Xtr_g); best = (-1, None); hist = []
    if device == 'cuda': torch.cuda.synchronize()
    t0 = time.time()
    for ep in range(epochs):
        model.train(); p = torch.randperm(n); tl = 0.
        for i in range(0, n, BS):
            b = p[i:i+BS]; bg = b.to(device)
            loss = F.binary_cross_entropy_with_logits(model(Xtr_g[bg], Ltr[b]), ytr_g[bg])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip); opt.step(); tl += loss.item() * len(b)
        vl, va = eval_sent(model, Xva_g, Lva, yva_g); hist.append((tl / n, vl, va))
        if va > best[0]: best = (va, {k: v.clone() for k, v in model.state_dict().items()})
    if device == 'cuda': torch.cuda.synchronize()
    tt = time.time() - t0; model.load_state_dict(best[1])
    return model, hist, tt

srows, shist = [], {}
for name, kw in SENT.items():
    for seed in SEEDS_SENT:
        model, hist, tt = train_sent(kw, seed)
        tl, ta = eval_sent(model, Xte_g, Lte, yte_g)
        srows.append(dict(Model=name, Seed=seed, Params=nparams(model), RecParams=nparams(model.rnn),
                          Val=max(h[2] for h in hist), Test=ta, Time_s=tt, TimePerEpoch=tt / SENT_EPOCHS))
        shist[(name, seed)] = hist
        print(f"{name:26s} seed {seed} | val {srows[-1]['Val']:.4f} | test {ta:.4f} | {tt:.0f}s total")
sraw = pd.DataFrame(srows); sraw.to_csv('results/D_sentiment_raw.csv', index=False)

g = sraw.groupby('Model', sort=False)
summary = pd.DataFrame({
    'Params': g['Params'].first(), 'Recurrent params': g['RecParams'].first(),
    'Val acc (%)': [f"{m*100:.2f} ± {s*100:.2f}" for m, s in zip(g['Val'].mean(), g['Val'].std())],
    'Test acc (%)': [f"{m*100:.2f} ± {s*100:.2f}" for m, s in zip(g['Test'].mean(), g['Test'].std())],
    'Time/epoch (s)': g['TimePerEpoch'].mean().round(1), 'Total time (s)': g['Time_s'].mean().round(0)}).reset_index()
summary.to_csv('results/D_sentiment_summary.csv', index=False); print(summary.to_string(index=False))

names = list(SENT); tm, ts = g['Test'].mean() * 100, g['Test'].std() * 100
fig, ax = plt.subplots(1, 3, figsize=(18, 5))
ax[0].barh(names, [tm[n] for n in names], xerr=[ts[n] for n in names], capsize=3)
ax[0].set_xlim(45, 95); ax[0].set_xlabel('Test accuracy (%)'); ax[0].set_title('Test accuracy'); ax[0].invert_yaxis(); ax[0].grid(alpha=.3, axis='x')
for k, xcol, xl in [(1, 'RecParams', 'Recurrent parameters'), (2, 'TimePerEpoch', 'Training time per epoch (s)')]:
    xs = g[xcol].mean()
    ax[k].scatter([xs[n] for n in names], [tm[n] for n in names], s=60)
    for n in names: ax[k].annotate(n, (xs[n], tm[n]), fontsize=7, xytext=(4, 4), textcoords='offset points')
    ax[k].set_xlabel(xl); ax[k].set_ylabel('Test accuracy (%)'); ax[k].set_title(f'Accuracy vs {xl.lower()}'); ax[k].grid(alpha=.3)
plt.tight_layout(); plt.savefig('results/D_sentiment_comparison.png', dpi=150); plt.show()

plt.figure(figsize=(8, 4.5))
for n in names: plt.plot(range(1, SENT_EPOCHS + 1), [h[2] * 100 for h in shist[(n, SEEDS_SENT[0])]], marker='o', ms=3, label=n)
plt.xlabel('Epoch'); plt.ylabel('Validation accuracy (%)'); plt.title('Validation accuracy (seed 0)'); plt.legend(fontsize=7); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig('results/D_sentiment_val_curves.png', dpi=150); plt.show()

tm = g['Test'].mean() * 100; tt = g['TimePerEpoch'].mean()
d = lambda a, b: f"{tm[a] - tm[b]:+.2f} pts"
print("Cell type (1L, masked):   RNN %.2f | LSTM %.2f | GRU %.2f" % (tm['SimpleRNN 1L'], tm['LSTM 1L'], tm['GRU 1L']))
print("Masking effect:           LSTM masked vs unmasked", d('LSTM 1L', 'LSTM 1L (no mask)'), "| GRU", d('GRU 1L', 'GRU 1L (no mask)'))
print("Stacking (LSTM 2L vs 1L):", d('LSTM 2L stacked', 'LSTM 1L'), "| time x%.2f" % (tt['LSTM 2L stacked'] / tt['LSTM 1L']))
print("Bidirectional (LSTM):    ", d('LSTM 1L bidirectional', 'LSTM 1L'), "| params x%.2f" % (g['RecParams'].first()['LSTM 1L bidirectional'] / g['RecParams'].first()['LSTM 1L']))
print("2L bidir vs 1L uni:      ", d('LSTM 2L bidirectional', 'LSTM 1L'), "| time x%.2f" % (tt['LSTM 2L bidirectional'] / tt['LSTM 1L']))
print("GRU vs LSTM (2L bidir):  ", d('GRU 2L bidirectional', 'LSTM 2L bidirectional'), "| time x%.2f" % (tt['GRU 2L bidirectional'] / tt['LSTM 2L bidirectional']))
print("Best model:", tm.idxmax(), f"({tm.max():.2f}%)")

"""### Overall Conclusion
1. **Vanishing and exploding gradients:** gradient norms in a plain RNN shrink or grow exponentially with sequence length, depending on the recurrent weight scale (vanishing at gain ≤ 1, exploding at gain 2.0 over 50 steps). At default initialisation LSTM and GRU gradients also shrink strongly over 100 steps.
2. **Memory task:** with curriculum training, LSTM and GRU recalled the first digit perfectly up to T=160 in both seeds, while the SimpleRNN failed or only partly learned in one of two seeds for T ≥ 40. Without the curriculum, all three cells failed from T=20, so the training recipe matters as much as the cell type.
3. **Gradient clipping** prevents divergence from exploding gradients (2 of 3 runs diverged without it, 0 of 3 with it), but it does not fix vanishing gradients.
4. **Sentiment classification:** GRU > LSTM >> SimpleRNN; masking matters for the LSTM (+8.5 points) but not for the GRU; stacking and bidirectionality gave small gains that are mostly within noise and cost 1.5–2.7× more training time. The best trade-off was a single-layer GRU.
5. **Caveats:** few seeds (2 for the memory task, 3 for sentiment); synthetic memory task; IMDB reviews truncated to 200 tokens; embeddings trained from scratch.
"""