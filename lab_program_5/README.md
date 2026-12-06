# Program 5: RNN and Backpropagation Through Time in NumPy, Gradient Check, Hidden-State Visualization and Spoken Digit Classification

**Name:** Shrey Kumar Singh
**USN:** 1BF24AI155
**College:** B.M.S. College of Engineering, Bangalore
**Department:** AIML

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1VDBa0DNNKBzokt0FfS5MCZRH7p0H8sEp?usp=sharing)

---

## 1. Aim
- Implement a basic RNN and backpropagation through time (BPTT) using NumPy.
- Verify the gradients numerically.
- Visualize hidden-state evolution.
- Classify spoken digits using MFCC sequences.

## 2. Theory
- **RNN step:** `h_t = tanh(x_t·Wxh + h_(t-1)·Whh + bh)`. For classification the last state is used: `logits = h_T·Why + by`, `loss = -log softmax(logits)[label]`.
- **BPTT:** the network is unrolled over time and the chain rule is applied backwards. At each step the gradient passes through the tanh (`1 - h_t²`), the weight gradients `Wxh`, `Whh`, `bh` are accumulated over all time steps, and the gradient is passed to the previous step through `Whhᵀ`.
- **Gradient check:** the analytic gradient is compared with the central difference `(L(θ+ε) − L(θ−ε)) / 2ε`. A relative error far below 1e-6 means the backward pass is correct.
- **Vanishing gradients:** the gradient is multiplied by `Whhᵀ` and `(1 − h²)` at every step back, so it shrinks (or grows) exponentially with the sequence length.
- **MFCC:** Mel-frequency cepstral coefficients summarize the short-time spectrum of speech with a few numbers per frame (13 here).

## 3. Setup
| Item | Details |
|---|---|
| Data | 3,000 spoken-digit recordings (digits 0 to 9), 13 MFCC coefficients per 20 ms frame |
| Sequence length | min 8, median 21, max 115 frames (truncated at 41 frames) |
| Split | 2,100 train / 450 validation / 450 test (stratified) |
| Model | Many-to-one tanh RNN, 64 hidden units, **5,642 parameters**, NumPy only |
| Training | Adam (lr 3e-3), batch size 32, 40 epochs, gradient clipping at norm 5, best-validation weights kept |
| Platform | Google Colab (CPU is enough) |

**How to run:** run `code.py` (or open the Colab notebook via the badge above and click **Runtime → Run all**).

## 4. Repository contents
```
lab_program_5/
├── README.md
├── code.py
└── results/        (plots and CSV tables)
```

---

## 5. Part A: MFCC sequences and data split

**Result plot: one MFCC sequence per digit and the sequence-length histogram**

![MFCC samples](results/A_mfcc_samples.png)

**Observations**
- 3,000 recordings were converted to 13-dimensional MFCC sequences. Lengths vary from 8 to 115 frames (median 21), so variable-length handling (masking) is needed.
- Sequences longer than 41 frames (98th percentile) are truncated. MFCCs are normalised with training-set statistics only.

---

## 6. Part B: RNN, BPTT and numerical gradient check

**Result plot**

![Gradient check](results/B_gradient_check.png)

**Result table:** [`results/B_gradient_check.csv`](results/B_gradient_check.csv)

| Parameter | Shape | Max abs diff | Relative error | Result |
|---|---|---|---|---|
| Wxh | (4, 5) | 5.06e-11 | 7.37e-11 | PASS |
| Whh | (5, 5) | 2.81e-11 | 5.50e-11 | PASS |
| bh | (5,) | 1.80e-11 | 6.75e-11 | PASS |
| Why | (5, 3) | 1.60e-11 | 4.34e-11 | PASS |
| by | (3,) | 1.47e-11 | 3.80e-10 | PASS |

**Observations**
- All 68 weights of a tiny RNN (4 inputs, 5 hidden units, 3 classes) agree with the numerical gradient, with relative errors between 4e-11 and 4e-10. All points of the scatter plot lie on the y = x line.
- The error-vs-ε plot is V-shaped: truncation error dominates for large ε and floating-point round-off for tiny ε. The lowest error (about 6e-11) occurs near ε = 1e-5.
- The check uses sequences of different lengths (6, 4, 5), so the masking of padded steps is verified as well.
- **Conclusion:** the BPTT implementation is correct.

---

## 7. Part C: Gradient flow through time

**Result plot**

![Gradient flow](results/C_gradient_flow.png)

**Result table:** [`results/C_gradient_flow.csv`](results/C_gradient_flow.csv)

Untrained RNN (64 hidden units), 64 sequences of 21 frames, orthogonal recurrent matrix scaled by the value shown:

| Scale of W_hh | Gradient at last step | Gradient at first step | Ratio (first / last) | Approx. factor per step |
|---|---|---|---|---|
| 0.5 | 0.0152 | 8.38e-12 | 5.5e-10 | 0.34 |
| 0.9 | 0.0152 | 4.31e-07 | 2.84e-05 | 0.59 |
| 1.0 | 0.0152 | 2.68e-06 | 1.77e-04 | 0.65 |
| 1.5 | 0.0150 | 1.62e-03 | 0.108 | 0.90 |

**Observations**
- The gradient decays exponentially going back in time (straight lines on the log plot). The last-step gradient is the same for all scales because it comes from the output layer.
- With scale 0.5 almost nothing reaches the first frame (ratio 5.5e-10). Even with scale 1.0 (norm-preserving) the gradient shrinks about 5,600 times over 20 steps because the tanh derivative is at most 1.
- No setting exploded within 21 steps; gradient clipping is still used in training as a safeguard. These values are for random, untrained weights.
- **Conclusion:** this is the vanishing-gradient problem of basic RNNs, the motivation for LSTM and GRU.

---

## 8. Part D: Training and classification of spoken digits

**Result plots**

*Training and validation loss/accuracy, and mean gradient norm*
![Training curves](results/D_training_curves.png)

*Confusion matrix (test set)*
![Confusion matrix](results/D_confusion_matrix.png)

**Result table:** [`results/D_hidden_size.csv`](results/D_hidden_size.csv)

| Metric | Value |
|---|---|
| Final train accuracy | 98.1% |
| Final validation accuracy | 93.8% |
| **Test accuracy** | **93.78%** (422 / 450) |
| Test loss | 0.242 |
| Training time | about 39 s |

Per-digit test accuracy (45 test samples each):

| Digit | Acc | Digit | Acc |
|---|---|---|---|
| 0 | 100.0% | 5 | 95.6% |
| 4 | 97.8% | 3 | 93.3% |
| 7 | 97.8% | 1 | 91.1% |
| 2 | 95.6% | 6 | 88.9% |
| | | 8 | 88.9% |
| | | 9 | 88.9% |

Hidden-size comparison:

| Hidden units | Params | Train | Val | Test | Time |
|---|---|---|---|---|---|
| 16 | 650 | 86.2% | 81.1% | 78.4% | 11 s |
| 32 | 1,802 | 94.2% | 90.9% | 90.4% | 16 s |
| 64 | 5,642 | 98.1% | 93.8% | 93.8% | 26 s |
| 128 | 19,466 | 96.8% | 95.3% | 94.9% | 70 s |

**Observations**
- Validation accuracy rose from 67% to 93.8%, and the best epoch was the last (40), so the model was still improving. The train-validation gap is about 4 points (mild overfitting), and the validation curve is noisy.
- The mean gradient norm per epoch stayed between about 1.3 and 6.4, with spikes above the clipping threshold (5) on some updates.
- Digits 6, 8 and 9 are the hardest (88.9%). The largest confusion is digit 8 predicted as 6 (5 cases).
- 16 hidden units underfit. Accuracy improves up to 64 units, and 128 units adds only +1.1 points for 3.5x the parameters and 2.7x the time (within noise for 450 test samples).
- Despite vanishing gradients (Part C), the RNN learns well here because digit utterances are short (median 21 frames).

---

## 9. Part E: Hidden-state evolution

**Result plots**

*Input MFCCs, hidden states before and after training, and class probability over time (digit 3)*
![Hidden states](results/E_hidden_states.png)

*Probability evolution for digits 0, 3, 6 and 9 (red = true class)*
![Probability evolution](results/E_prob_evolution.png)

*PCA of final hidden states and hidden-state trajectories*
![Hidden-state PCA](results/E_hidden_pca.png)

**Observations**
- Before training the hidden states look like a noisy random projection of the input. After training many units saturate near ±1 and change at specific frames.
- For digit 3 the model first favours other digits (4, 5, 6, 9) and switches to the correct class at about frame 19, then stays near 1.0. Digit 0 becomes confident only in the last 4 frames, and digit 6 peaks at 0.98 but ends at 0.78. (The readout at intermediate frames is not trained; it only shows how evidence builds up.)
- In the PCA plot the final hidden states cluster by digit. Digits 0 and 2 are well separated, while 6, 8 and 3 lie close together and 5 and 9 overlap, which matches the confusion matrix.
- Trajectories for digits 0, 5 and 9 start near the centre, wind through the space and end in different regions.

---

## 10. Conclusion
1. A basic tanh RNN with BPTT was implemented in NumPy, with a mask for variable-length sequences.
2. BPTT gradients matched numerical gradients for all 68 weights (relative error below 4e-10).
3. Gradients vanish exponentially going back in time (about 0.34 to 0.65 per step for scales 0.5 to 1.0), the core limitation of basic RNNs.
4. The RNN (5,642 parameters) reached **93.78% test accuracy** on spoken digits. Digits 6, 8 and 9 were the hardest.
5. Hidden size 16 underfit, and 64 to 128 units worked best with diminishing returns beyond 64.
6. The hidden state accumulates information over the utterance and the final states cluster by digit.

## 11. Limitations
- The split is random by recording, so the same speakers appear in train, validation and test. Accuracy on unseen speakers would likely be lower.
- Single seed and a 450-sample test set (about ±1.1% standard error), so small differences are not conclusive.
- A vanilla RNN has no gates, so long sequences are harder for it. LSTM or GRU would be the natural next step.
