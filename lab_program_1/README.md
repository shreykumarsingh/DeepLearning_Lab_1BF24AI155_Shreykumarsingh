# Gradient Descent, Optimizers, Regularization and Residual MLPs on Fashion-MNIST

**Name:** Shrey Kumar Singh | **USN:** 1BF24AI155
**College:** B.M.S. College of Engineering, Bangalore | **Department:** AIML | **Subject:** Deep Learning (24AM5PCDEL)
**Lab Program:** 1

**Colab notebook:** [Open in Google Colab](https://colab.research.google.com/drive/102UQd-E_mISAn6muE6_JdMi0iKQkAKw7?usp=sharing)


## Contents
1. [Overview](#1-overview)
2. [Folder structure](#2-folder-structure)
3. [Setup and experimental design](#3-setup-and-experimental-design)
4. [Part A: Batch, stochastic and mini-batch GD](#part-a-batch-stochastic-and-mini-batch-gd)
5. [Part B: Optimizers and learning-rate schedules](#part-b-optimizers-and-learning-rate-schedules)
6. [Part C: Overfitting and regularization](#part-c-overfitting-and-regularization)
7. [Part D: Early stopping](#part-d-early-stopping)
8. [Part E: Plain vs residual MLP](#part-e-plain-vs-residual-mlp)
9. [Summary, conclusion and limitations](#summary-and-conclusion)
10. [How to run and tools used](#how-to-run-and-tools-used)

---

## 1. Overview
**Aim:** Train a Multi-Layer Perceptron (MLP) on a small subset of Fashion-MNIST and study how the training method changes the result.

| Part | Question | Main finding |
|---|---|---|
| A | How do batch, stochastic and mini-batch GD differ? | Mini-batch GD gave nearly SGD's accuracy at about 1/15 of the time |
| B | Which optimizer and learning-rate schedule works best? | Cosine decay gave the best mean test accuracy (83.4%) |
| C | How do dropout, L2 and augmentation affect overfitting? | The gap fell from 15.7 to 3.1 points, but test accuracy did not rise |
| D | What does early stopping do? | Stopped at epoch 13 (best epoch 6) and saved 87 epochs |
| E | Do residual connections help deep MLPs? | Plain-32 failed (8.6%), residual-32 reached 80.8% |

![Pipeline](results/fig_pipeline.png)

---

## 2. Folder structure
```
lab_program_1/
  README.md
  del_lab_1.py
  results/
    fig_pipeline.png             overview diagram
    fig_gd_concept.png           how the three GD variants split an epoch
    fig_architectures.png        plain vs residual layer
    A_gd_variants.png            A_gd_variants.csv
    B_optimizers_schedulers.png  B_test_accuracy.csv    fig_B_heatmap.png
    C_regularization.png         C_regularization.csv   fig_C_accuracy_gap.png
    D_early_stopping.png         D_early_stopping.txt
    E_plain_vs_residual.png      E_plain_vs_residual.csv  fig_E_depth_vs_accuracy.png
    outputs.txt                  everything the notebook printed
```

---

## 3. Setup and experimental design

### Data
| Item | Value |
|---|---|
| Dataset | Fashion-MNIST: 28x28 grayscale images, 10 clothing classes |
| Subset | 3000 train / 1000 validation / 2000 test (random, seed 0) |
| Input | Flattened to 784 values |
| Normalization | x' = (x/255 - 0.2860) / 0.3530 (dataset mean and std) |
| Roles | Train = learn weights, validation = detect overfitting and stop training, test = final unbiased score |

A small training set is used on purpose so overfitting is easy to see and every experiment runs in seconds to minutes.

### Model
`MLP(width, depth, dropout, residual)`: an input layer (784 to width), `depth - 1` hidden layers (width to width), each with ReLU and optional dropout, and an output layer (width to 10 class scores). Loss: cross-entropy.

![Architectures](results/fig_architectures.png)

### Settings used in each experiment
| Part | Model | Optimizer and LR | Epochs | Batch size | Other |
|---|---|---|---|---|---|
| A | 128 wide, 2 layers | SGD: 0.5 (batch), 0.05 (mini-batch), 0.005 (SGD) | 20 | 1000 / 32 / 1 | trained on first 1000 samples |
| B | 256 wide, 3 layers | SGD 0.05, Momentum 0.01, Nesterov 0.01, Adagrad 0.01, RMSprop 0.001, Adam 0.001 | 30 | 64 | schedules: constant, StepLR (x0.5 every 10 epochs), Cosine |
| C | 512 wide, 3 layers | Adam 0.001 | 60 | 64 | dropout 0.3, L2 weight 1e-4, augmentation (shift up to 2 px, horizontal flip, noise std 0.1) |
| D | 512 wide, 3 layers | Adam 0.001 | up to 100 | 64 | patience 7, best weights restored |
| E | 128 wide, 4 / 16 / 32 layers | Adam 0.001 | 30 | 64 | plain vs residual, same seed |

Every run uses seed 0, so runs that differ in one setting can be compared fairly.

### Key ideas used
| Idea | Formula or rule |
|---|---|
| Gradient descent | w <- w - lr x gradient |
| Updates per epoch | ceil(N / batch size) |
| Momentum | v <- 0.9 v + g, w <- w - lr v |
| Adagrad / RMSprop | divide lr by sqrt of accumulated (Adagrad) or moving average (RMSprop) squared gradients |
| Adam | momentum + RMSprop with bias correction |
| StepLR | lr_t = lr0 x 0.5^floor(t/10) |
| Cosine | lr_t = lr0 x 0.5 x (1 + cos(pi t / T)) |
| L2 regularization | loss + 1e-4 x sum(w^2) over weights |
| Dropout | randomly zero 30% of activations during training |
| Residual layer | h = x + ReLU(W x), so dh/dx = 1 + dF/dx |

---

## Part A: Batch, stochastic and mini-batch GD
The three methods use the same update rule. They differ only in how many samples compute each gradient.

![GD concept](results/fig_gd_concept.png)

| Method | Batch size | Updates / epoch | Total updates | LR | Final train loss | Final val acc | Time |
|---|---|---|---|---|---|---|---|
| Batch GD | 1000 | 1 | 20 | 0.5 | 1.124 | 0.562 | 0.4 s |
| Mini-batch GD | 32 | 32 | 640 | 0.05 | 0.233 | 0.803 | 1.8 s |
| SGD | 1 | 1000 | 20000 | 0.005 | 0.078 | 0.809 | 26.5 s |

![Part A](results/A_gd_variants.png)

**Observations**
- Batch GD made only 20 updates in 20 epochs, so it is under-trained (val acc 56.2%). Its loss also jumped to about 3.4 at epoch 5, which suggests that lr = 0.5 is too large for it.
- SGD reached the lowest training loss (0.078) and the best validation accuracy (80.9%), but it was about 15 times slower than mini-batch GD and about 66 times slower than batch GD.
- Mini-batch GD reached 80.3% validation accuracy, only 0.6 points below SGD, in 1.8 s. It gives the best accuracy-to-time trade-off.
- Smaller batches give more frequent but noisier updates, which is why they need a smaller learning rate.

---

## Part B: Optimizers and learning-rate schedules
Six optimizers x three schedules = 18 runs. Values are **test accuracy**.

| Optimizer | Constant | StepLR | Cosine |
|---|---|---|---|
| Adagrad | 0.8280 | 0.8325 | 0.8365 |
| Adam | 0.8280 | 0.8305 | 0.8335 |
| Momentum | 0.8225 | 0.8300 | 0.8320 |
| Nesterov | 0.8205 | 0.8270 | **0.8370** |
| RMSprop | 0.8280 | 0.8255 | 0.8355 |
| SGD | 0.8300 | 0.8250 | 0.8315 |
| **Mean** | 0.8262 | 0.8284 | **0.8343** |

![Heatmap](results/fig_B_heatmap.png)

![Part B](results/B_optimizers_schedulers.png)

**Observations**
- Cosine decay gave the highest mean test accuracy (83.43%), followed by StepLR (82.84%) and constant LR (82.62%).
- The best single run was Nesterov with Cosine (83.70%), and the worst was Nesterov with a constant LR (82.05%).
- Plain SGD started slowest (about 51% validation accuracy after epoch 1, against about 75% for Adam), but it caught up in later epochs. Adaptive optimizers and momentum learn faster at the start.
- All 18 results lie within a 1.65-point range. With 2000 test images the standard error is about 0.8 points and only one seed was used, so most differences between individual optimizers are within noise. Only the benefit of a decaying schedule shows up consistently across optimizers.

---

## Part C: Overfitting and regularization
| Config | Train acc | Val acc | Gap (train - val) | Test acc |
|---|---|---|---|---|
| Baseline | 0.9990 | 0.842 | 0.1570 | **0.8370** |
| Dropout 0.3 | 0.9810 | 0.845 | 0.1360 | 0.8295 |
| L2 1e-4 | 0.9887 | 0.824 | 0.1647 | 0.8260 |
| Augmentation | 0.8917 | 0.820 | 0.0717 | 0.8120 |
| All combined | 0.8603 | 0.829 | **0.0313** | 0.8185 |

![Part C accuracy and gap](results/fig_C_accuracy_gap.png)

![Part C curves](results/C_regularization.png)

**Observations**
- The baseline overfits clearly: training accuracy is 99.9%, training loss falls to about 0, and validation loss rises from about 0.5 (around epoch 5) to about 1.36 at epoch 60.
- Augmentation and the combined setup keep validation loss flat at about 0.5 to 0.6 and shrink the gap from 15.7 points to 7.2 and 3.1 points.
- L2 with 1e-4 hardly changed the behaviour (gap 16.5 points), so this strength is too weak to matter. Dropout reduced the gap a little (13.6 points).
- A smaller gap did not give a higher test accuracy. The baseline had the best test accuracy (83.7%) even though its validation loss was worst. Accuracy only counts the arg-max class, while loss also punishes overconfident wrong predictions, so loss can rise while accuracy stays flat.
- Augmentation lowers training accuracy to 89%, so within 60 epochs it may be under-trained. A longer schedule might let it catch up.

---

## Part D: Early stopping
Training stops when validation loss has not improved for 7 epochs in a row, and the weights from the best epoch are restored.

| Result | Value |
|---|---|
| Best epoch (lowest val loss) | 6 |
| Stopped at epoch | 13 |
| Epochs saved (out of 100) | 87 |
| Test accuracy | 0.8055 |

![Part D](results/D_early_stopping.png)

**Observations**
- Validation loss was lowest at epoch 6 and then rose while training loss kept falling, which is the typical overfitting pattern. Training stopped at epoch 13, saving 87 of the 100 epochs.
- The restored model (epoch 6) has 80.55% test accuracy, which is lower than the 60-epoch baseline in Part C (83.7%). Early stopping here selects by validation loss, and for this data the accuracy kept improving after the loss started to rise. So early stopping saves time and prevents overconfident predictions, but it does not always give the best accuracy.
- In the plot the x-axis starts at 0, so the green line for epoch 6 appears at x = 5.

---

## Part E: Plain vs residual MLP
Plain and residual models have identical parameter counts at each depth, so the skip connection is the only difference.

| Model | Params | Train acc | Val acc | Test acc |
|---|---|---|---|---|
| Plain-4 | 151,306 | 0.9700 | 0.808 | 0.8185 |
| Residual-4 | 151,306 | 0.9947 | 0.824 | 0.8250 |
| Plain-16 | 349,450 | 0.6253 | 0.609 | 0.5865 |
| Residual-16 | 349,450 | 0.9590 | 0.815 | 0.8075 |
| Plain-32 | 613,642 | 0.1080 | 0.096 | 0.0855 |
| Residual-32 | 613,642 | 0.9300 | 0.815 | 0.8080 |

![Depth vs accuracy](results/fig_E_depth_vs_accuracy.png)

![Part E](results/E_plain_vs_residual.png)

**Observations**
- Plain networks get worse as depth increases: test accuracy is 81.9% at 4 layers, 58.7% at 16 layers and 8.6% at 32 layers. Plain-32 did not learn at all. Its training loss stayed at about 2.30 (= ln 10, the loss of a model that predicts all 10 classes equally), and its accuracy stayed near the 10% chance level.
- Residual networks stay trainable at every depth (80.8% at 32 layers) because the skip connection gives gradients a direct path (dh/dx = 1 + dF/dx).
- Extra depth did not improve accuracy on this small dataset. The best model was Residual-4 (82.5%). Residual connections prevent the failure of deep networks, but they do not make deeper networks better here.

---

## Summary and conclusion

### Best result in each part
| Part | Best setting | Result |
|---|---|---|
| A | Mini-batch GD (best accuracy per second) | 80.3% val acc in 1.8 s |
| B | Nesterov with Cosine | 83.70% test acc |
| C | Baseline (highest test acc); All combined (smallest gap) | 83.70% test acc; gap 3.1 points |
| D | Early stopping, patience 7 | Stopped at epoch 13, 80.55% test acc |
| E | Residual-4 (best); Residual-32 (deepest that trains) | 82.50% test acc; 80.80% test acc |

### Conclusions
1. **GD variants:** mini-batch GD gave nearly the accuracy of SGD (80.3% vs 80.9%) at about 1/15 of its time. Batch GD was fast but under-trained and unstable at lr = 0.5.
2. **Optimizers and schedules:** cosine decay gave the best mean test accuracy (83.4%). Differences between optimizers (within 1.65 points) are small compared with the noise of a single seed on 2000 test images.
3. **Regularization:** the baseline overfitted strongly. Augmentation plus dropout plus L2 cut the train-validation gap from 15.7 to 3.1 points, but test accuracy did not improve here.
4. **Early stopping:** stopped at epoch 13 and saved 87 epochs, but gave 80.6% test accuracy, below the fully trained baseline.
5. **Residual connections:** plain MLPs failed at depth 16 and 32, while residual MLPs reached about 81% at every depth.

### Limitations
- One seed per run, so differences of about 1 point are not conclusive.
- Only 3000 training images were used, and test accuracy is measured on 2000 images (standard error about 0.8 points).
- Learning rates were set once and not tuned for each optimizer, and the regularization strengths (dropout 0.3, L2 1e-4) were not tuned either.

---

## How to run and tools used
1. Run `del_lab_1.py` (or open the Colab link above).
2. Runtime > Change runtime type > T4 GPU.
3. Run all cells from top to bottom. The dataset downloads automatically.

**Tools:** Python, PyTorch, torchvision (Fashion-MNIST), NumPy, pandas, Matplotlib, Google Colab (GPU).
