# -*- coding: utf-8 -*-
# Required packages: pip install -q librosa soundfile
import os, subprocess
if not os.path.isdir('free-spoken-digit-dataset'):
    subprocess.run(['git', 'clone', '-q', '--depth', '1', 'https://github.com/Jakobovski/free-spoken-digit-dataset.git'], check=True)

import numpy as np, matplotlib.pyplot as plt, pandas as pd, glob, time
import librosa
from sklearn.model_selection import train_test_split
np.random.seed(0)

files = sorted(glob.glob('free-spoken-digit-dataset/recordings/*.wav'))
print(len(files), "recordings | example:", os.path.basename(files[0]))

"""Part A, MFCC sequences and data split
"""

SR, N_MFCC = 8000, 13

def mfcc_seq(path):
    y, _ = librosa.load(path, sr=SR)
    m = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC, n_fft=400, hop_length=160, n_mels=40, fmax=SR // 2)
    return m.T                                                   # (T frames, 13 coefficients); 20 ms hop

seqs   = [mfcc_seq(f) for f in files]
labels = np.array([int(os.path.basename(f).split('_')[0]) for f in files])
lengths = np.array([len(s) for s in seqs])
T_MAX = int(np.percentile(lengths, 98))                          # longer sequences are truncated (rare)
print(f"Sequences: {len(seqs)} | feature dim: {N_MFCC} | length min/median/max: {lengths.min()}/{int(np.median(lengths))}/{lengths.max()} | T_MAX={T_MAX}")

# Stratified 70 / 15 / 15 split
idx = np.arange(len(seqs))
tr, tmp = train_test_split(idx, test_size=0.30, stratify=labels, random_state=0)
va, te  = train_test_split(tmp, test_size=0.50, stratify=labels[tmp], random_state=0)
print("Train/Val/Test sizes:", len(tr), len(va), len(te))

# Normalise each MFCC coefficient with TRAIN statistics only
allf = np.concatenate([seqs[i] for i in tr]); mu, sd = allf.mean(0), allf.std(0) + 1e-8
seqs = [(s - mu) / sd for s in seqs]

# ---- Visualise: one MFCC sequence per digit + length histogram ----
fig, ax = plt.subplots(2, 6, figsize=(16, 5.5))
for d in range(10):
    i = np.where(labels == d)[0][0]; a = ax.ravel()[d]
    a.imshow(seqs[i].T, aspect='auto', origin='lower', cmap='viridis'); a.set_title(f"Digit {d} ({len(seqs[i])} frames)", fontsize=9)
    a.set_xlabel('Frame'); a.set_ylabel('MFCC coeff')
ax.ravel()[10].hist(lengths, bins=25); ax.ravel()[10].set_title('Sequence lengths'); ax.ravel()[10].set_xlabel('Frames')
ax.ravel()[10].axvline(T_MAX, color='r', ls='--'); ax.ravel()[11].axis('off')
plt.tight_layout(); plt.savefig('A_mfcc_samples.png', dpi=150); plt.show()

"""### Result: MFCC sequences and data split
- Dataset: **3,000 recordings** (digits 0 to 9), each converted to a sequence of **13 MFCC coefficients** per frame (20 ms hop).
- Sequence length: minimum 8, median 21, maximum 115 frames. Sequences longer than **41 frames** (the 98th percentile) are truncated.
- Stratified split: **2,100 train / 450 validation / 450 test**. MFCCs are normalised with training-set statistics only.

**Conclusion:** Each spoken digit becomes a variable-length sequence of 13-dimensional vectors, so a recurrent network (not a plain MLP) is the natural model.
"""

"""Part B, the RNN and BPTT (NumPy)
"""

def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

def cross_entropy(logits, y):
    return -np.log(softmax(logits)[np.arange(len(y)), y] + 1e-12).mean()

class RNN:
    """Many-to-one tanh RNN:  h_t = tanh(x_t Wxh + h_{t-1} Whh + bh),  logits = h_T Why + by.
    Variable-length sequences are handled with a mask: after a sequence ends its hidden state is simply held."""
    def __init__(self, D, H, C, seed=0, rec_scale=1.0):
        rng = np.random.RandomState(seed); self.D, self.H, self.C = D, H, C
        q, _ = np.linalg.qr(rng.randn(H, H))                              # orthogonal recurrent matrix
        self.p = {'Wxh': rng.randn(D, H) / np.sqrt(D), 'Whh': q * rec_scale, 'bh': np.zeros(H),
                  'Why': rng.randn(H, C) / np.sqrt(H),  'by': np.zeros(C)}

    def forward(self, X, mask):
        B, T, _ = X.shape; p = self.p
        h = np.zeros((B, self.H)); hs = np.zeros((T + 1, B, self.H)); hn_all = np.zeros((T, B, self.H))
        for t in range(T):
            hn = np.tanh(X[:, t] @ p['Wxh'] + h @ p['Whh'] + p['bh'])
            m = mask[:, t:t+1]
            h = m * hn + (1 - m) * h                                      # hold state after the sequence ends
            hn_all[t] = hn; hs[t + 1] = h
        return h @ p['Why'] + p['by'], (X, mask, hs, hn_all)

    def backward(self, cache, logits, y):
        """Backpropagation through time. Returns gradients and the mean norm of dL/dh_t for every t."""
        X, mask, hs, hn_all = cache; B, T, _ = X.shape; p = self.p
        d = softmax(logits); d[np.arange(B), y] -= 1; d /= B                 # dL/dlogits
        g = {k: np.zeros_like(v) for k, v in p.items()}
        g['Why'] = hs[T].T @ d; g['by'] = d.sum(0)
        dh = d @ p['Why'].T                                               # dL/dh_T
        dh_norms = np.zeros(T)
        for t in reversed(range(T)):
            dh_norms[t] = np.linalg.norm(dh, axis=1).mean()
            m = mask[:, t:t+1]
            da = (dh * m) * (1 - hn_all[t] ** 2)                          # through tanh
            g['Wxh'] += X[:, t].T @ da
            g['Whh'] += hs[t].T @ da                                      # hs[t] is h_{t-1}
            g['bh']  += da.sum(0)
            dh = da @ p['Whh'].T + dh * (1 - m)                           # pass the gradient to the previous step
        return g, dh_norms

def make_batch(ids):
    L = np.array([min(len(seqs[i]), T_MAX) for i in ids]); T = L.max()
    X = np.zeros((len(ids), T, N_MFCC))
    for b, i in enumerate(ids): X[b, :L[b]] = seqs[i][:L[b]]
    mask = (np.arange(T)[None, :] < L[:, None]).astype(float)
    return X, mask, labels[ids]

# ---------------- Numerical gradient check ----------------
def numerical_grads(net, loss_fn, eps):
    out = {}
    for k, w in net.p.items():
        num = np.zeros_like(w)
        for ix in np.ndindex(w.shape):
            old = w[ix]; w[ix] = old + eps; lp = loss_fn(); w[ix] = old - eps; lm = loss_fn(); w[ix] = old
            num[ix] = (lp - lm) / (2 * eps)
        out[k] = num
    return out

rng = np.random.RandomState(1)
D_, H_, C_, B_, T_ = 4, 5, 3, 3, 6                                        # tiny network so every weight can be checked
net_gc = RNN(D_, H_, C_, seed=1)
Xg = rng.randn(B_, T_, D_); yg = np.array([0, 2, 1])
mask_g = (np.arange(T_)[None, :] < np.array([6, 4, 5])[:, None]).astype(float)   # different sequence lengths
loss_fn = lambda: cross_entropy(net_gc.forward(Xg, mask_g)[0], yg)

logits, cache = net_gc.forward(Xg, mask_g); ana, _ = net_gc.backward(cache, logits, yg)
num = numerical_grads(net_gc, loss_fn, 1e-5)

rows = []
for k in net_gc.p:
    a, n = ana[k], num[k]
    rel = np.linalg.norm(a - n) / (np.linalg.norm(a) + np.linalg.norm(n) + 1e-20)
    rows.append(dict(Parameter=k, Shape=str(a.shape), MaxAbsDiff=np.abs(a - n).max(), RelError=rel, Result='PASS' if rel < 1e-6 else 'FAIL'))
dfgc = pd.DataFrame(rows); print(dfgc.to_string(index=False, float_format=lambda v: f"{v:.2e}")); dfgc.to_csv('B_gradient_check.csv', index=False)

# error vs epsilon
epss = 10.0 ** -np.arange(1, 11); errs = []
for e in epss:
    nn_ = numerical_grads(net_gc, loss_fn, e)
    A = np.concatenate([ana[k].ravel() for k in net_gc.p]); N = np.concatenate([nn_[k].ravel() for k in net_gc.p])
    errs.append(np.linalg.norm(A - N) / (np.linalg.norm(A) + np.linalg.norm(N)))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
A = np.concatenate([ana[k].ravel() for k in net_gc.p]); N = np.concatenate([num[k].ravel() for k in net_gc.p])
ax[0].scatter(N, A, s=18); lim = [min(A.min(), N.min()), max(A.max(), N.max())]; ax[0].plot(lim, lim, 'r--', label='y = x')
ax[0].set_xlabel('Numerical gradient'); ax[0].set_ylabel('BPTT gradient'); ax[0].set_title('All 68 weights: BPTT vs numerical'); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].loglog(epss, errs, 'o-'); ax[1].set_xlabel('epsilon'); ax[1].set_ylabel('relative error'); ax[1].set_title('Gradient-check error vs step size'); ax[1].grid(alpha=.3, which='both')
plt.tight_layout(); plt.savefig('B_gradient_check.png', dpi=150); plt.show()

"""### Result: Numerical gradient check of BPTT
Tiny network (4 inputs, 5 hidden units, 3 classes, sequences of different lengths), every weight checked with central differences (ε = 1e-5):

| Parameter | Shape | Max abs diff | Relative error | Result |
|---|---|---|---|---|
| Wxh | (4, 5) | 5.06e-11 | 7.37e-11 | PASS |
| Whh | (5, 5) | 2.81e-11 | 5.50e-11 | PASS |
| bh | (5,) | 1.80e-11 | 6.75e-11 | PASS |
| Why | (5, 3) | 1.60e-11 | 4.34e-11 | PASS |
| by | (3,) | 1.47e-11 | 3.80e-10 | PASS |

- All 68 weights agree with the numerical gradient (relative errors between 4e-11 and 4e-10, far below the 1e-6 threshold). In the scatter plot all points lie on the y = x line.
- The error-vs-ε plot has a V shape: the error falls as ε shrinks (less truncation error), is lowest (about 6e-11) near ε = 1e-5, and rises again for very small ε because of floating-point round-off. This is the expected behaviour.
- The check includes sequences of lengths 6, 4 and 5 in one batch, so the masking of padded steps is also verified.

**Conclusion:** The BPTT implementation is correct.
"""

"""Part C, gradient flow through time
"""

L0 = int(np.median(lengths))
ids = [i for i in tr if len(seqs[i]) >= L0][:64]                          # sequences of at least L0 frames, cut to exactly L0
Xf = np.stack([seqs[i][:L0] for i in ids]); mf = np.ones(Xf.shape[:2]); yf = labels[ids]
print(f"{len(ids)} sequences, {L0} time steps each")

fig, ax = plt.subplots(figsize=(8, 4.5)); rows = []
for s in [0.5, 0.9, 1.0, 1.5]:
    n_ = RNN(N_MFCC, 64, 10, seed=0, rec_scale=s)
    lg, ch = n_.forward(Xf, mf); _, dn = n_.backward(ch, lg, yf)
    ax.semilogy(range(L0), dn / dn[-1], label=f"scale of W_hh = {s}")
    rows.append(dict(RecScale=s, GradAtLastStep=dn[-1], GradAtFirstStep=dn[0], Ratio_first_over_last=dn[0] / dn[-1]))
ax.set_xlabel('Time step t'); ax.set_ylabel('||dL/dh_t|| relative to the last step'); ax.set_title('Gradient flow backwards through time (untrained RNN)')
ax.legend(); ax.grid(alpha=.3, which='both'); plt.tight_layout(); plt.savefig('C_gradient_flow.png', dpi=150); plt.show()
dfgf = pd.DataFrame(rows); print(dfgf.to_string(index=False, float_format=lambda v: f"{v:.3g}")); dfgf.to_csv('C_gradient_flow.csv', index=False)

"""### Result: Gradient flow through time (untrained RNN, 64 hidden units, 64 sequences of 21 frames)

| Scale of W_hh | Gradient at last step | Gradient at first step | Ratio (first / last) | Approx. factor per step back |
|---|---|---|---|---|
| 0.5 | 0.0152 | 8.38e-12 | 5.5e-10 | 0.34 |
| 0.9 | 0.0152 | 4.31e-07 | 2.84e-05 | 0.59 |
| 1.0 | 0.0152 | 2.68e-06 | 1.77e-04 | 0.65 |
| 1.5 | 0.0150 | 1.62e-03 | 0.108 | 0.90 |

- The gradient at the last step is the same for every scale (about 0.015) because it comes straight from the output layer. What changes is how fast it shrinks as it travels back through time.
- On the log-scale plot the curves are straight lines, so the gradient decays **exponentially** with the number of steps back.
- With a small recurrent scale (0.5) the gradient reaching the first frame is about 1e-10 of the final one, so early frames get practically no learning signal.
- Even with scale 1.0 (an orthogonal, norm-preserving W_hh) the gradient shrinks by a factor of about 5,600 over 20 steps. The tanh derivative (1 − h²) is at most 1, so it shrinks the gradient at every step in addition to W_hh.
- Scale 1.5 lost only 89% over 20 steps. No setting exploded within 21 steps; explosion would need larger scales or longer sequences (not tested here). Gradient clipping is still used in training as a safeguard.
- These measurements use random, untrained weights, so training can change them.

**Conclusion:** This is the vanishing-gradient problem of basic RNNs. The influence of early frames on the loss decays exponentially with distance, which limits learning from long sequences and motivates gated models such as LSTM and GRU.
"""

"""Part D, training and classification
"""

class Adam:
    def __init__(self, params, lr=3e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps, self.t = lr, b1, b2, eps, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}; self.v = {k: np.zeros_like(v) for k, v in params.items()}
    def step(self, params, grads):
        self.t += 1
        for k in params:
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * grads[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * grads[k] ** 2
            mh = self.m[k] / (1 - self.b1 ** self.t); vh = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)

def evaluate(net, ids, bs=256):
    L = A = 0.; preds = []
    for i in range(0, len(ids), bs):
        X, m, y = make_batch(ids[i:i+bs]); lg, _ = net.forward(X, m)
        L += cross_entropy(lg, y) * len(y); preds.append(lg.argmax(1))
    preds = np.concatenate(preds); return L / len(ids), (preds == labels[ids]).mean(), preds

def train(net, tr_ids, va_ids, epochs=40, bs=32, lr=3e-3, clip=5.0, seed=0, verbose=True):
    rng = np.random.RandomState(seed); opt = Adam(net.p, lr)
    h = dict(tr_loss=[], tr_acc=[], va_loss=[], va_acc=[], gnorm=[]); best = (1e9, None); t0 = time.time()
    for ep in range(epochs):
        perm = rng.permutation(tr_ids); tl = ta = 0.; gn_ep = []
        for i in range(0, len(perm), bs):
            X, m, y = make_batch(perm[i:i+bs]); lg, cache = net.forward(X, m)
            g, _ = net.backward(cache, lg, y)
            gn = np.sqrt(sum((v ** 2).sum() for v in g.values())); gn_ep.append(gn)
            if gn > clip: g = {k: v * clip / gn for k, v in g.items()}      # gradient clipping (global norm)
            opt.step(net.p, g)
            tl += cross_entropy(lg, y) * len(y); ta += (lg.argmax(1) == y).sum()
        vl, va, _ = evaluate(net, va_ids)
        h['tr_loss'].append(tl / len(perm)); h['tr_acc'].append(ta / len(perm)); h['va_loss'].append(vl); h['va_acc'].append(va); h['gnorm'].append(np.mean(gn_ep))
        if vl < best[0]: best = (vl, {k: v.copy() for k, v in net.p.items()}, ep + 1)
        if verbose and (ep % 5 == 0 or ep == epochs - 1): print(f"ep {ep+1:2d}/{epochs} | train loss {tl/len(perm):.3f} acc {ta/len(perm):.3f} | val loss {vl:.3f} acc {va:.3f}")
    net.p = best[1]; h['best_epoch'] = best[2]; h['time'] = time.time() - t0          # keep the weights with the lowest validation loss
    return h

HID = 64
net_init = RNN(N_MFCC, HID, 10, seed=0)                                    # untrained copy (same seed), used later for visualisation
net = RNN(N_MFCC, HID, 10, seed=0)
hist = train(net, tr, va, epochs=40)
tl_, ta_, pred = evaluate(net, te)
print(f"\nBest epoch: {hist['best_epoch']} | TEST accuracy: {ta_:.4f} | test loss {tl_:.4f} | time {hist['time']:.0f}s | parameters: {sum(v.size for v in net.p.values())}")

fig, ax = plt.subplots(1, 3, figsize=(16, 4))
ax[0].plot(hist['tr_loss'], label='train'); ax[0].plot(hist['va_loss'], label='val'); ax[0].set_title('Loss')
ax[1].plot(hist['tr_acc'], label='train'); ax[1].plot(hist['va_acc'], label='val'); ax[1].set_title('Accuracy')
ax[2].plot(hist['gnorm']); ax[2].set_title('Mean gradient norm (before clipping)')
for a in ax: a.set_xlabel('Epoch'); a.grid(alpha=.3)
ax[0].legend(); ax[1].legend(); plt.tight_layout(); plt.savefig('D_training_curves.png', dpi=150); plt.show()

yt = labels[te]; cm = np.zeros((10, 10), int); np.add.at(cm, (yt, pred), 1)
plt.figure(figsize=(6.5, 5.5)); plt.imshow(cm, cmap='Blues'); plt.colorbar(); plt.xticks(range(10)); plt.yticks(range(10))
for i in range(10):
    for j in range(10): plt.text(j, i, cm[i, j], ha='center', va='center', fontsize=8, color='white' if cm[i, j] > cm.max() / 2 else 'black')
plt.xlabel('Predicted digit'); plt.ylabel('True digit'); plt.title('Confusion matrix (test)'); plt.tight_layout(); plt.savefig('D_confusion_matrix.png', dpi=150); plt.show()
print(pd.Series(cm.diagonal() / cm.sum(1), index=range(10)).round(3).rename('per-digit accuracy').to_string())

# ---- Hidden-size comparison ----
rowsH = []
for H in [16, 32, 64, 128]:
    n_ = RNN(N_MFCC, H, 10, seed=0); h_ = train(n_, tr, va, epochs=40, verbose=False)
    rowsH.append(dict(Hidden=H, Params=sum(v.size for v in n_.p.values()), TrainAcc=h_['tr_acc'][-1],
                      ValAcc=evaluate(n_, va)[1], TestAcc=evaluate(n_, te)[1], BestEpoch=h_['best_epoch'], Time_s=round(h_['time'])))
dfH = pd.DataFrame(rowsH).round(4); print("\n", dfH.to_string(index=False)); dfH.to_csv('D_hidden_size.csv', index=False)

"""### Result: Training and classification of spoken digits
RNN with 64 hidden units (**5,642 parameters**), Adam (lr 3e-3), batch 32, 40 epochs, gradient clipping at norm 5; the weights with the lowest validation loss are kept.

| Metric | Value |
|---|---|
| Final train accuracy | 98.1% |
| Final validation accuracy | 93.8% |
| **Test accuracy** | **93.78%** (422 / 450) |
| Test loss | 0.242 |
| Training time | about 39 s |

- Validation accuracy rose from 67% (epoch 1) to 93.8%, and the best epoch was the last one (40), so the model was still improving.
- The train-validation gap is about 4 points, which is mild overfitting. The validation curve is noisy (for example a dip at epoch 16), which is typical for a small batch and a small validation set.
- The mean gradient norm per epoch stayed between about 1.3 and 6.4, with occasional spikes above the clipping threshold of 5, so clipping was active on some updates.
- **Per-digit test accuracy:** 0 = 100%, 4 = 97.8%, 7 = 97.8%, 2 = 95.6%, 5 = 95.6%, 3 = 93.3%, 1 = 91.1%, and the weakest are 6, 8 and 9 at 88.9% each.
- The largest confusion is digit 8 predicted as 6 (5 cases). Other errors are 6 as 8, 1 as 9 and 9 as 1 (2 each).

**Hidden-size comparison**

| Hidden units | Params | Train | Val | Test | Time |
|---|---|---|---|---|---|
| 16 | 650 | 86.2% | 81.1% | 78.4% | 11 s |
| 32 | 1,802 | 94.2% | 90.9% | 90.4% | 16 s |
| 64 | 5,642 | 98.1% | 93.8% | 93.8% | 26 s |
| 128 | 19,466 | 96.8% | 95.3% | 94.9% | 70 s |

- 16 units underfit (86% train accuracy). Accuracy improves up to 64 units, and 128 units gives only +1.1 points for 3.5x the parameters and 2.7x the time. That difference is within noise for a 450-sample test set.

**Conclusion:** A basic RNN with only 5,642 parameters classifies spoken digits with about 94% test accuracy, even though gradients vanish over long spans (Part C). Digits are short (median 21 frames), and the recurrent weights are learned during training.
"""

"""Part E, hidden-state evolution
"""

def run_one(model, i):
    X, m, y = make_batch(np.array([i])); lg, (_, _, hs, _) = model.forward(X, m)
    H_t = hs[1:, 0, :].T                                                   # (H, T)
    P_t = np.stack([softmax(hs[t + 1] @ model.p['Why'] + model.p['by'])[0] for t in range(hs.shape[0] - 1)]).T   # (10, T): readout after every frame
    return X[0], H_t, P_t

# correctly classified test sample for the digits we want to show
digits = [0, 3, 6, 9]; show = {}
for d in digits:
    cand = [i for i, p_ in zip(te, pred) if labels[i] == d and p_ == d]
    show[d] = cand[0] if cand else te[np.where(labels[te] == d)[0][0]]

# ---- Figure 1: one utterance, input -> hidden states (untrained vs trained) -> prediction over time ----
d0 = digits[1]; Xs, Hu, _ = run_one(net_init, show[d0]); _, Ht, Pt = run_one(net, show[d0])
fig, ax = plt.subplots(4, 1, figsize=(9, 11))
ax[0].imshow(Xs.T, aspect='auto', origin='lower', cmap='viridis'); ax[0].set_title(f"Input MFCC sequence (digit {d0})"); ax[0].set_ylabel('MFCC coeff')
ax[1].imshow(Hu, aspect='auto', cmap='coolwarm', vmin=-1, vmax=1); ax[1].set_title('Hidden states BEFORE training (random weights)'); ax[1].set_ylabel('Hidden unit')
im = ax[2].imshow(Ht, aspect='auto', cmap='coolwarm', vmin=-1, vmax=1); ax[2].set_title('Hidden states AFTER training'); ax[2].set_ylabel('Hidden unit')
for c in range(10): ax[3].plot(Pt[c], lw=3 if c == d0 else 1, label=f"digit {c}")
ax[3].set_title('Class probability read out from h_t after every frame'); ax[3].set_xlabel('Time step (frame)'); ax[3].set_ylabel('Probability'); ax[3].legend(fontsize=6, ncol=5)
plt.colorbar(im, ax=ax[2], fraction=0.02); plt.tight_layout(); plt.savefig('E_hidden_states.png', dpi=150); plt.show()

# ---- Figure 2: prediction evolution for several digits ----
fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
for a, d in zip(ax, digits):
    _, _, P = run_one(net, show[d])
    for c in range(10): a.plot(P[c], lw=3 if c == d else 0.8, color='C3' if c == d else 'gray')
    a.set_title(f"True digit {d}: P(correct) at the end = {P[d, -1]:.2f}"); a.set_xlabel('Time step'); a.set_ylim(0, 1.02); a.grid(alpha=.3)
ax[0].set_ylabel('Probability (red = true class)'); plt.tight_layout(); plt.savefig('E_prob_evolution.png', dpi=150); plt.show()

# ---- Figure 3: PCA of final hidden states and of hidden-state trajectories ----
finals = []
for i in range(0, len(te), 256):
    X, m, y = make_batch(te[i:i+256]); _, (_, _, hs, _) = net.forward(X, m); finals.append(hs[-1])
finals = np.concatenate(finals); mean = finals.mean(0); U, S, Vt = np.linalg.svd(finals - mean, full_matrices=False); W2 = Vt[:2].T
fig, ax = plt.subplots(1, 2, figsize=(13, 5.5)); cmap = plt.get_cmap('tab10')
for d in range(10):
    z = (finals[labels[te] == d] - mean) @ W2; ax[0].scatter(z[:, 0], z[:, 1], s=14, color=cmap(d), label=str(d))
ax[0].set_title('Final hidden state h_T of every test utterance (PCA)'); ax[0].legend(ncol=5, fontsize=7, title='digit'); ax[0].grid(alpha=.3)
for d in [0, 5, 9]:
    for i in [j for j in te if labels[j] == d][:5]:
        _, Hs_, _ = run_one(net, i); z = (Hs_.T - mean) @ W2
        ax[1].plot(z[:, 0], z[:, 1], '-', color=cmap(d), alpha=.7); ax[1].scatter(z[0, 0], z[0, 1], marker='o', color=cmap(d), s=25); ax[1].scatter(z[-1, 0], z[-1, 1], marker='*', color=cmap(d), s=90)
ax[1].set_title('Hidden-state trajectories (o = start, * = end) for digits 0, 5, 9'); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig('E_hidden_pca.png', dpi=150); plt.show()

np.savez('rnn_digit_weights.npz', **net.p)

"""### Result: Hidden-state evolution
- **Heatmaps:** before training, the hidden states look like a noisy random projection of the input. After training, many units saturate near ±1 and switch at specific frames, so the state has become a structured summary of the utterance.
- **Class probability over time (digit 3):** the model first favours other digits (4, then 5, then 6 and 9) while only part of the word has been heard, then switches to digit 3 at about frame 19 and stays near 1.0. The readout at intermediate frames is not trained, so it only shows how the evidence builds up.
- **Other digits:** digit 0 becomes confident only in the last 4 frames, digit 9 at about frame 14 to 15 (final probability 1.00), and digit 6 reaches 0.98 at frame 8 but falls to 0.78 by the end, so later frames can reduce confidence.
- **PCA of final hidden states:** utterances cluster by digit. Digits 0 and 2 are well separated, while 6, 8 and 3 lie close together in the upper left and 5 and 9 overlap on the left. This matches the confusion matrix (8 vs 6, 6 vs 8).
- **Trajectories (digits 0, 5, 9):** all start near the centre and wind through the space, ending in different regions: digit 0 on the right, digits 5 and 9 in neighbouring regions at the lower left.

**Conclusion:** The hidden state accumulates information over time and the final state separates most digits, with errors occurring where the clusters overlap.

## Conclusion
1. A basic tanh RNN and its BPTT were implemented in NumPy, with a mask for variable-length sequences.
2. The BPTT gradients matched numerical gradients for all 68 weights (relative error below 4e-10), so the implementation is correct.
3. Gradients vanish exponentially going back in time (about 0.34 to 0.65 per step for scales 0.5 to 1.0), which is the core limitation of basic RNNs.
4. The RNN (5,642 parameters) reached **93.78% test accuracy** on spoken digits from 13-dimensional MFCC sequences. Digits 6, 8 and 9 were the hardest.
5. Hidden size 16 underfit, and 64 to 128 units worked best, with diminishing returns beyond 64.
6. The hidden states build up evidence over the utterance, and the final states cluster by digit.

**Limitations:** the random split puts the same speakers in train, validation and test, so accuracy on unseen speakers would likely be lower. Results use one seed, and the test set has only 450 samples (about ±1.1% standard error).
"""
