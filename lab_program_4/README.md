# Program 4: Multi-kernel 1D CNN for AG News with Character–Word Fusion

**Name:** Shrey Kumar Singh
**USN:** 1BF24AI155
**College:** B.M.S. College of Engineering, Bangalore
**Department:** AIML
**Subject:** Deep Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1LyCZ-lf9nLBWkp8tzC0zV9rOqZn6ASjs?usp=sharing)
---

## 1. Aim
To build a multi-kernel 1D CNN for AG News topic classification and compare it with a mean-pooled embedding baseline, then add one student-designed extension, **character–word feature fusion for robustness to spelling errors**, and measure its contribution with an ablation.

## 2. Setup
| Item | Details |
|---|---|
| Dataset | AG News: 108,000 train / 12,000 validation / 7,600 test (4 balanced classes: World, Sports, Business, Sci/Tech) |
| Tokenisation | lower-cased alphanumeric tokens, max 64 tokens per text; 30,002-entry word vocabulary (built from train only) |
| Models | mean-pool baseline, multi-kernel 1D CNN, character-CNN, character–word fusion |
| Framework | PyTorch |
| Platform | Google Colab (T4 GPU, mixed precision) |
| Training | Adam, lr 2e-3 with cosine decay, batch 256, 5 epochs, best-validation checkpoint |
| Seeds | 0, 1, 2 (results are mean ± std over 3 seeds) |

**How to run:** run `del_lab_4.py` (or open the Colab notebook via the badge above, select **Runtime → Change runtime type → T4 GPU**, then click **Runtime → Run all**).

## 3. Repository contents
```
lab_program_4/
├── README.md
├── del_lab_4.py
└── results/
```

---

## 4. Part A: Data and Typo-noise Generator
A word-level model turns every misspelled word into `<unk>` and loses its information. To test robustness, a typo generator corrupts a chosen fraction of words in the **test set** by applying one random edit (swap two neighbouring letters, delete, insert or substitute a letter). Words shorter than 3 characters are left unchanged.

Example at 50% corruption: `government announces ngw eonomic polocy fvr techunology comapnies`

| Test set | Share of tokens that are `<unk>` |
|---|---|
| Clean | 1.5% |
| 10% typos | 8.5% |
| 20% typos | 15.3% |

Typos therefore directly remove information from a word-only model: the `<unk>` rate rises tenfold at 20% corruption.

---

## 5. Part B: Models and Extension

**Baseline (A):** embedding → masked mean over tokens → linear classifier.

**Multi-kernel 1D CNN (C):** embedding → parallel Conv1d with kernel widths 2, 3, 4, 5 (100 filters each) → ReLU → global max-pooling → concatenation → dropout → linear.

**Extension: character–word fusion.** A small character-level CNN builds one vector for every token from its spelling, so a typo'd word still resembles the original. It is fused with the word vector in two ways:
- **Concat (E):** concatenate the word and character vectors.
- **Gated (F):** `g = sigmoid(W[w; c])`, `x = g · w + (1 − g) · tanh(P c)`, so the model learns per token and per dimension whether to trust the word vector or the character vector.

Word dropout (10% of words replaced by `<unk>` during training) is applied to all word-based models so they learn to use other cues.

| ID | Model | Params |
|---|---|---|
| A | Mean-pool baseline | 3,840,772 |
| B | CNN, single kernel (3) | 3,879,160 |
| C | CNN, multi-kernel (2,3,4,5) | 4,021,460 |
| D | Char-only CNN | 146,932 |
| E | Word + char, concat | 4,166,388 |
| F | Word + char, gated | 4,073,204 |
| G | F + typo-augmented training | 4,073,204 |

Model G is trained on a 50/50 mix of clean and 10%-typo copies of each text (same number of steps as the others).

---

## 6. Part C: Ablation Results
All models are tested on the clean test set and on test sets with 5%, 10% and 20% of words corrupted.

**Output:**
![Part C robustness](results/ablation_robustness.png)

Test accuracy (%), mean ± std over 3 seeds:

| Model | 0% typos | 5% | 10% | 20% | Drop 0→20% | Time |
|---|---|---|---|---|---|---|
| A Mean-pool baseline | 90.85 ± 0.07 | 90.77 ± 0.12 | 90.43 ± 0.19 | 90.00 ± 0.17 | 0.85 | 7 s |
| B CNN k=(3) | 91.00 ± 0.26 | 90.72 ± 0.21 | 90.44 ± 0.30 | 89.90 ± 0.30 | 1.11 | 8 s |
| C CNN k=(2,3,4,5) | 91.46 ± 0.37 | 91.21 ± 0.26 | 90.79 ± 0.28 | 89.97 ± 0.16 | 1.49 | 20 s |
| D Char-only CNN | 87.98 ± 0.25 | 87.80 ± 0.23 | 87.46 ± 0.40 | 86.79 ± 0.42 | 1.19 | 48 s |
| E Word+Char concat | **91.80 ± 0.07** | 91.61 ± 0.16 | 91.26 ± 0.14 | 90.63 ± 0.19 | 1.18 | 63 s |
| F Word+Char gated | 91.72 ± 0.07 | 91.50 ± 0.06 | **91.39 ± 0.15** | 90.44 ± 0.08 | 1.28 | 62 s |
| G Gated + typo-aug training | **91.80 ± 0.09** | 91.61 ± 0.10 | 91.35 ± 0.09 | **90.73 ± 0.17** | 1.07 | 60 s |

Differences between components:

| Comparison | Clean | 20% typos |
|---|---|---|
| Multi-kernel vs single kernel (C − B) | +0.45 | +0.07 |
| CNN vs mean-pool (C − A) | +0.61 | −0.03 |
| Char fusion vs word-only (F − C) | +0.26 | +0.47 |
| Concat vs gated (E − F) | +0.08 | +0.18 |
| Typo-aug training vs none (G − F) | +0.08 | +0.29 |
| Char-only vs word-only (D − C) | −3.48 | −3.18 |

**Observations**
- The multi-kernel CNN beats the mean-pooled baseline by 0.6 points on clean text, and beats the single-kernel CNN by 0.45 points. Seed variation is 0.26–0.37 points, so this is suggestive but not conclusive.
- Character–word fusion (E, F, G) gives the best accuracy at every typo level. At 20% typos the fused models score 90.4–90.7% against about 90.0% for the word-only CNN and the baseline.
- The character-only model is 3.5 points worse than word-only, so characters complement words but do not replace them.
- Concat and gated fusion are within seed noise of each other, so neither is clearly better.
- Typo-augmented training (G) adds 0.29 points at 20% typos over F, but it is within seed noise and the average seed std is about 0.1–0.2 points.
- All models lose only about 1 point at 20% typos. The baseline's drop is the smallest (0.85), but only because its accuracy starts lower. AG News topics are carried by many redundant words, so a 15% `<unk>` rate hurts less than expected.
- Fusion models cost 3× more training time than the CNN (62 s vs 20 s).

---

## 7. Part D: Training Curves

**Output:**
![Training curves](results/training_curves.png)


---

## 8. Part E: Why Does the Extension Help? (Gate and Errors)

**Gate analysis.** On the 10% typo test set, the average gate value (1 = trust the word vector) was:

| Token type | Mean gate |
|---|---|
| Known words | 0.614 |
| `<unk>` (typo'd or rare) words | 0.537 |

The gate shifts towards the character vector on unknown words, as intended, but the shift is modest (about 0.08). Note that `<unk>` also includes genuinely rare words, not only typos.

**Confusion matrices (10% typos):**

![Confusion matrices](results/confusion_matrices.png)

- Both the baseline and model G confuse **Business** and **Sci/Tech** the most (for example Business→Sci/Tech: 167 for A, 157 for G). Topic overlap between these two classes limits accuracy more than typos do.
- Model G improves on the baseline mainly for **Sports** (1844 → 1864 correct), with small gains for Business and Sci/Tech.
- On clean text, the most frequent error of the CNN (model C) is also Business → Sci/Tech (164 cases).

---

## 9. Conclusion
1. The multi-kernel CNN improves on the mean-pooled baseline (91.46% vs 90.85% clean), and multiple kernels beat a single kernel by 0.45 points.
2. The extension, character–word fusion, gives the best accuracy at every noise level: +0.26 points on clean text and +0.47 points at 20% typos over the word-only CNN (F vs C), with a lower seed variance (std ≈ 0.07 vs 0.37 clean).
3. Gains are modest. A character-only model is much weaker (87.98%), and all models lose only about 1 point at 20% typos, so the benefit of fusion is real but small on this dataset.
4. Gated and concat fusion perform about the same, and typo-augmented training gives a small extra gain at high noise (+0.29 points at 20%) that is within noise.
5. The gate behaves as designed, relying slightly less on the word vector for unknown words (0.54 vs 0.61).
6. Caveats: 3 seeds and 5 epochs; embeddings trained from scratch (not pretrained); typos are synthetic, not real human misspellings; texts truncated to 64 tokens. Fusion costs about 3× the training time of the plain CNN.
