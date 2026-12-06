# Program 6: RNN, LSTM and GRU: Memory, Gradients, Clipping and Sentiment Classification

**Name:** Shrey Kumar Singh
**USN:** 1BF24AI155
**College:** B.M.S. College of Engineering, Bangalore
**Department:** AIML
**Subject:** Deep Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1Y57qJNT-fXHrKWJuSUekJWODN97SSxrW?usp=sharing)
---

## 1. Aim
To compare SimpleRNN, LSTM and GRU on a synthetic memory task, investigate vanishing and exploding gradients and gradient clipping, and extend an IMDB sentiment classifier to stacked and bidirectional recurrent layers with masking for padded sequences, comparing accuracy, parameter count and training time.

## 2. Setup
| Item | Details |
|---|---|
| Memory task | sequence of T random digits (0-9); the label is the **first** digit (chance = 10%); one-hot inputs, hidden size 64 |
| Sentiment data | IMDB: 22,500 train / 2,500 validation / 25,000 test reviews; 20,000-word vocabulary; reviews truncated or padded to 200 tokens (post-padding) |
| Sentiment models | Embedding (100) → recurrent stack (hidden 128, dropout 0.3) → last hidden state(s) → linear classifier |
| Framework | PyTorch |
| Platform | Google Colab (T4 GPU) |
| Training | Adam (lr 2e-3) with gradient clipping at 1.0 (except Part C); memory task: batch 128; sentiment: batch 64, 5 epochs, best-validation checkpoint |
| Seeds | memory task: 0, 1; sentiment: 0, 1, 2 (mean ± std) |

**How to run:** run `del_lab_6.py` (or open the Colab notebook via the badge above, select **Runtime → Change runtime type → T4 GPU**, then click **Runtime → Run all**).

## 3. Repository contents
```
lab_program_6/
├── README.md
├── del_lab_6.py
└── results/
```

---

## 4. Part A: Synthetic Memory Task
The network must output the first of T random digits after reading the whole sequence, so accuracy at long T measures how far information can be carried. Sequence lengths T = 10, 20, 40, 80, 160.

**First attempt (no curriculum, 2000 steps from a cold start):** all three cells stayed at chance for T ≥ 20 (loss stuck at 2.303 = ln 10). This was a training failure, not a memory limit, and it showed that the training recipe matters. The final experiment therefore uses **curriculum training**: the same model is trained on T = 5, 10, 20, … up to the target length (1000 steps per stage), with Adam and clipping at 1.0. The LSTM forget-gate bias is initialised to 1.

**Output:**
![Part A memory vs length](results/A_memory_vs_length.png)

Accuracy (%) by sequence length (mean of 2 seeds; the two seeds in brackets):

| T | SimpleRNN | LSTM | GRU |
|---|---|---|---|
| 10 | 100.0 | 100.0 | 100.0 |
| 20 | 100.0 | 100.0 | 100.0 |
| 40 | 83.0 (100 / 66.0) | 100.0 | 100.0 |
| 80 | 82.5 (100 / 65.1) | 100.0 | 100.0 |
| 160 | 82.2 (100 / 64.4) | 100.0 | 100.0 |

| Cell | Params (hidden 64) | Time at T=160 |
|---|---|---|
| SimpleRNN | 5,514 | 15 s |
| GRU | 15,242 | 16 s |
| LSTM | 20,106 | 16-17 s |

**Observations**
- LSTM and GRU solved the task perfectly at every length up to 160, in both seeds.
- The SimpleRNN was reliable only up to T=20. From T=40 on, one seed reached 100% and the other stayed at about 65%, so the mean of about 82% hides a bimodal outcome.
- The GRU matched the LSTM even though only the LSTM received the forget-gate bias trick, so the advantage comes from gating, not from that initialisation.
- Gating costs 3-4× the parameters of the SimpleRNN for only about 5-10% more training time.
- Only 2 seeds were used, and runs for different T share the same early curriculum stages, so the lengths are not independent trials.

---

## 5. Part B: Vanishing and Exploding Gradients
The norm of the gradient ‖∂L/∂h_t‖ was measured at every time step with a manual loop over `RNNCell`, `LSTMCell` and `GRUCell` (the loss uses the final state only).

**Output:**
![Part B gradient profiles](results/B_gradient_profiles.png)

**Default initialisation, T = 100** (ratio of the gradient at t=1 to the gradient at t=T):

| Cell | g(t=1) | g(t=T) | Ratio |
|---|---|---|---|
| SimpleRNN (tanh) | 0 (float32 underflow) | 8.48e-03 | 0 |
| LSTM | 1.60e-22 | 8.47e-03 | 1.89e-20 |
| GRU | 9.54e-23 | 8.45e-03 | 1.13e-20 |

**ReLU SimpleRNN, T = 50, different recurrent weight scales:**

| Orthogonal gain | Ratio g(t=1) / g(t=T) | Behaviour |
|---|---|---|
| 0.5 | 0 | vanishing |
| 1.0 | 2.43e-09 | vanishing |
| 1.5 | 1.81 | roughly balanced |
| 2.0 | 1.18e+07 | exploding |

**Observations**
- At default initialisation, the gradient reaching the first of 100 steps is vanishingly small for all three cells, including LSTM and GRU. For example, the LSTM forget gate starts near 0.5, so the signal roughly halves at each step.
- In the SimpleRNN the weight scale decides between vanishing and exploding behaviour, and the stable region is narrow, which makes plain RNNs hard to train on long sequences.

---

## 6. Part C: Gradient Clipping
An exploding-gradient setting: ReLU SimpleRNN with recurrent gain 1.6, T = 30, plain SGD (lr 0.05, 600 steps), 3 seeds. Compared: no clipping, clip norm 5, clip norm 1.

**Output:**
![Part C gradient clipping](results/C_gradient_clipping.png)

| Clip | Diverged runs (of 3) | Max gradient norm | Mean final accuracy |
|---|---|---|---|
| none | 2 | 721,596 | 0.102 |
| 5.0 | 0 | 369.4 | 0.323 |
| 1.0 | 0 | 369.4 | **0.966** |

**Observations**
- Without clipping, gradient norms reached about 7×10⁵ and 2 of 3 runs diverged to NaN.
- Clipping removed all divergence. Clip norm 1.0 trained best (96.6%), while clip norm 5.0 learned more slowly (32.3% in the same 600 steps), so the threshold matters.
- The maximum pre-clip norm (369.4) is identical for the two clipped settings because it occurs at the first step, before clipping can change the trajectory.
- Clipping fixes exploding gradients only. It does nothing for vanishing gradients.

---

## 7. Part D: Sentiment Classification (Stacked, Bidirectional, Masked)
The classifier uses the final hidden state(s) of the last layer (both directions for bidirectional models). **Masking** uses `pack_padded_sequence`, so each review stops at its true length. Without masking, the padded tensor is fed directly and the final state is computed after running through the padding. Dataset facts: mean review length 160 tokens, 42% of reviews truncated at 200 tokens, 20% of the tensor is padding.

**Output:**
![Part D sentiment comparison](results/D_sentiment_comparison.png)
![Part D validation curves](results/D_sentiment_val_curves.png)

| Model | Total params | Recurrent params | Val acc (%) | Test acc (%) | Time/epoch |
|---|---|---|---|---|---|
| SimpleRNN 1L | 2,029,569 | 29,440 | 73.51 ± 3.18 | 73.19 ± 3.09 | 5.0 s |
| LSTM 1L | 2,117,889 | 117,760 | 86.20 ± 0.22 | 84.63 ± 0.83 | 4.8 s |
| GRU 1L | 2,088,449 | 88,320 | 88.41 ± 0.10 | 86.38 ± 0.35 | 4.6 s |
| LSTM 1L (no mask) | 2,117,889 | 117,760 | 77.39 ± 3.22 | 76.10 ± 3.23 | 2.6 s |
| GRU 1L (no mask) | 2,088,449 | 88,320 | 87.77 ± 0.30 | 86.15 ± 0.22 | 1.8 s |
| LSTM 2L stacked | 2,249,985 | 249,856 | 86.41 ± 0.48 | 84.85 ± 0.78 | 7.8 s |
| LSTM 1L bidirectional | 2,235,777 | 235,520 | 86.71 ± 0.88 | 84.38 ± 0.83 | 7.3 s |
| LSTM 2L bidirectional | 2,631,041 | 630,784 | 87.28 ± 0.93 | 85.53 ± 0.93 | 12.6 s |
| GRU 2L bidirectional | 2,473,345 | 473,088 | 88.72 ± 0.55 | **86.79 ± 0.30** | 12.3 s |

Key comparisons:

| Comparison | Test accuracy | Cost |
|---|---|---|
| GRU vs LSTM (1L, masked) | +1.75 pts | 25% fewer recurrent params |
| Masking, LSTM | +8.53 pts | 1.8× slower |
| Masking, GRU | +0.23 pts (within noise) | 2.5× slower |
| Stacking (LSTM 2L vs 1L) | +0.23 pts | 1.62× time |
| Bidirectional (LSTM 1L) | −0.25 pts | 2.0× recurrent params, 1.52× time |
| LSTM 2L bidirectional vs 1L | +0.90 pts | 2.63× time |
| GRU 2L bidirectional vs GRU 1L | +0.41 pts | 5.4× recurrent params, 2.7× time |

**Observations**
- **Cell type:** gated cells far outperform the SimpleRNN (73.2% with high variance across seeds). The GRU beats the LSTM by 1.75 points with fewer parameters, and all three GRU seeds beat all three LSTM seeds.
- **Masking:** without it the LSTM loses 8.5 points because its final state is computed after many padding tokens. The GRU is unaffected (86.4% vs 86.2%), so for this model masking costs time and gives no accuracy gain.
- **Depth and direction:** stacking and a backward direction did not help the LSTM beyond seed noise (std about 0.8). The best model, the 2-layer bidirectional GRU (86.79%), improves on the 1-layer GRU by only 0.41 points.
- **Best trade-off:** a single-layer GRU. Masked it gives 86.4% at 4.6 s per epoch, and unmasked it gives 86.2% at 1.8 s per epoch.
- All accuracies are lowered by truncation to 200 tokens, which cuts the ending of 42% of reviews.

---

## 8. Conclusion
1. Gradient norms in a plain RNN shrink or grow exponentially with sequence length depending on the recurrent weight scale (vanishing at gain ≤ 1, exploding at gain 2.0 over 50 steps). At default initialisation LSTM and GRU gradients also shrink strongly over 100 steps.
2. On the memory task with curriculum training, LSTM and GRU recalled the first digit perfectly up to T=160 in both seeds, while the SimpleRNN was unreliable from T=40 (one seed 100%, one about 65%). Without the curriculum all three cells failed from T=20, so the training recipe matters as much as the cell type.
3. Gradient clipping prevents divergence from exploding gradients (2 of 3 runs diverged without it, 0 of 3 with it), but it does not fix vanishing gradients, and the threshold affects speed of learning.
4. On IMDB, GRU > LSTM >> SimpleRNN. Masking matters for the LSTM (+8.5 points) but not for the GRU. Stacking and bidirectionality gave small gains, mostly within noise, at 1.5-2.7× the training time. The single-layer GRU is the best trade-off.
5. Caveats: 2 seeds for the memory task and 3 for sentiment; synthetic memory task with a curriculum and an LSTM-only forget-bias initialisation; IMDB reviews truncated to 200 tokens; embeddings trained from scratch.
