# Hugging Face Hub, NumPy Convolution and Pooling, and a CNN on CIFAR-10

**Name:** Shrey Kumar Singh | **USN:** 1BF24AI155
**College:** B.M.S. College of Engineering, Bangalore | **Department:** AIML | **Subject:** Deep Learning (24AM5PCDEL)
**Lab Program:** 2 (self-learning, continuous evaluation)

**Colab notebook:** [Open in Google Colab](https://colab.research.google.com/drive/16h16lsCOnoAO1naUFvC9BdNDFCF17b9o#scrollTo=FNY-wlpAWkSd)

## Contents
1. [Aim and overview](#1-aim-and-overview)
2. [Folder structure](#2-folder-structure)
3. [Environment](#3-environment)
4. [Part 1: Hugging Face Hub, dataset loading and model cards](#4-part-1-hugging-face-hub-dataset-loading-and-model-cards)
5. [Part 2: Convolution and max-pooling in NumPy](#5-part-2-convolution-and-max-pooling-in-numpy)
6. [Part 3: Kernel size, stride and padding](#6-part-3-kernel-size-stride-and-padding)
7. [Part 4: A basic CNN for CIFAR-10](#7-part-4-a-basic-cnn-for-cifar-10)
8. [Part 5: Effect of kernel size, padding and stride on the CNN](#8-part-5-effect-of-kernel-size-padding-and-stride-on-the-cnn)
9. [Part 6: Saving the model and writing a model card](#9-part-6-saving-the-model-and-writing-a-model-card)
10. [Summary, conclusion and limitations](#10-summary-conclusion-and-limitations)
11. [How to run](#11-how-to-run)
12. [Glossary](#12-glossary)

---

## 1. Aim and overview
**Aim:** Introduce the Hugging Face Hub, dataset loading and model cards. Implement convolution and max-pooling using NumPy. Explore kernel size, stride and padding, and build a basic CNN for CIFAR-10 classification.

| Part | What was done | Main result |
|---|---|---|
| 1 | Loaded CIFAR-10 from the Hub (full, sliced and streaming) and read the model card of `microsoft/resnet-18` | 50,000 train and 10,000 test images of 32x32 RGB, 10 classes |
| 2 | Wrote `conv2d` and `maxpool` in NumPy and compared them with PyTorch | All 8 comparisons matched; the output-size formula was correct in all 18 cases |
| 3 | Applied blur, sharpen and Sobel filters and varied kernel size, stride and padding on one image | Output sizes 30x30, 32x32, 16x16 and 8x8 as predicted |
| 4 | Trained a 3-block CNN (620,810 parameters) for 15 epochs | **81.61% test accuracy**; cat (64.1%) was the hardest class and automobile (90.7%) the easiest |
| 5 | Compared 5 CNN designs (kernel size, padding, pooling vs stride) for 8 epochs each | k=5 was best (80.26%); stride-2 convolution was clearly worse than max-pooling |
| 6 | Saved the weights and generated a model card | `cifar10_basic_cnn.pt` and `MODEL_CARD.md` |

---

## 2. Folder structure
```
lab_program_2/
  README.md
  del_lab_2.py                
  results/
    01_cifar10_classes.png       one sample image per class
    02_filters_3x3.png           blur, sharpen, Sobel-X, Sobel-Y
    03_blur_kernel_sizes.png     blur with 3, 7, 11 and 15 kernels
    04_stride_padding.png        stride and padding effects
    05_edges_and_pooling.png     edge map and max-pooling
    06_training_curves.png       CNN loss and accuracy curves
    07_confusion_matrix.png      test confusion matrix
    08_sample_predictions.png    12 test predictions
    09_layer1_filters.png        learned first-layer filters
    10_feature_maps.png          feature maps after layer 1
    11_design_comparison.png     validation accuracy of 5 designs
    fig_cnn_architecture.png  fig_maxpool_example.png  fig_per_class_accuracy.png
    fig_train_val_gap.png     fig_design_comparison_bars.png
    conv_pool_checks.csv  output_size_formula.csv  stride_padding.csv
    training_log.csv  per_class_accuracy.csv  design_comparison.csv
    outputs.txt                  everything the notebook printed
```

---

## 3. Environment
| Item | Value |
|---|---|
| Platform | Google Colab with GPU (`cuda`) |
| Libraries | PyTorch, NumPy, pandas, Matplotlib, Hugging Face `datasets` and `huggingface_hub` |
| Dataset | CIFAR-10 (`uoft-cs/cifar10`) from the Hugging Face Hub |
| Random seeds | `torch.manual_seed(0)` and `np.random.seed(0)`; every model in Part 5 uses seed 0 |

The notebook prints a warning that requests to the Hub are unauthenticated. This is harmless for public datasets and models. A `HF_TOKEN` only gives higher rate limits.

---

## 4. Part 1: Hugging Face Hub, dataset loading and model cards

### 4.1 The Hugging Face Hub
The Hub hosts datasets, models and demo apps. Each one is a Git-based repository, so it has files, versions and a README (the "card").

### 4.2 Loading a dataset
`load_dataset("uoft-cs/cifar10")` downloads, caches and structures the dataset in one call. It returns a `DatasetDict` with typed splits.

| Item | Value from the run |
|---|---|
| Splits | `train`: 50,000 rows, `test`: 10,000 rows |
| Features | `img` (image column) and `label` (class label) |
| Class names | airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck |
| Sample 0 | 32x32 RGB image, label 0 = airplane |
| Slicing | `split="train[:100]"` loaded 100 rows |
| Streaming | `streaming=True` returned the first example (label 0) without downloading the whole dataset |

![Classes](results/01_cifar10_classes.png)

Each image is only 32x32 pixels, so objects are small and often blurry. This is what makes CIFAR-10 harder than digit datasets.

### 4.3 Model cards
A **model card** is the README of a model. It has a YAML metadata header (license, datasets, tags, metrics) and a text body (description, intended use, limitations, training data, evaluation, how to use). It lets others understand and use a model responsibly.

The notebook loaded the card of `microsoft/resnet-18` with `ModelCard.load`:

| Item | Value |
|---|---|
| Model | `microsoft/resnet-18` (about 57,855 downloads at the time of the run) |
| Tags | transformers, pytorch, tf, safetensors, resnet, image-classification |
| YAML header | datasets: `imagenet-1k`, license: `apache-2.0`, tags: vision and image-classification, plus `widget` examples |
| Body sections | title and disclaimer, Model description, Intended uses and limitations, How to use |

The card explains that ResNet introduced residual connections, which allow training networks with a very large number of layers, and that it won the 2015 ILSVRC and COCO competitions.

---

## 5. Part 2: Convolution and max-pooling in NumPy

### 5.1 Theory
**Convolution (as used in CNN libraries):** a kernel slides over the input. At each position the kernel is multiplied element-wise with the patch under it and the products are summed. Strictly this is cross-correlation, because the kernel is not flipped.

For input `x` of shape (C, H, W) and F kernels of shape (C, kh, kw):

`out[f, i, j] = sum over c, u, v of w[f, c, u, v] * x[c, i*s + u, j*s + v] + b[f]`

**Max-pooling** takes the maximum of each k x k window, which reduces the size and keeps the strongest response.

**Output size:** `out = floor((n + 2p - k) / s) + 1`, where n = input size, k = kernel size, p = padding and s = stride.

### 5.2 Implementation
```
conv2d(x, w, b, s, p):  pad x -> sliding_window_view -> keep every s-th window -> einsum('chwij,fcij->fhw')
maxpool(x, k, s):       sliding_window_view -> keep every s-th window -> max over the window
```
`sliding_window_view` builds all patches at once, `[::s, ::s]` applies the stride, and `einsum` does the multiply-and-sum without Python loops.

### 5.3 Verification against PyTorch
Input: random 3x16x16; convolution kernels: 4 filters of 3x3x3.

| Operation | Settings | Output shape | Matches PyTorch |
|---|---|---|---|
| Convolution | stride 1, pad 0 | (4, 14, 14) | True |
| Convolution | stride 1, pad 1 | (4, 16, 16) | True |
| Convolution | stride 2, pad 0 | (4, 7, 7) | True |
| Convolution | stride 2, pad 1 | (4, 8, 8) | True |
| Convolution | stride 3, pad 2 | (4, 6, 6) | True |
| Max-pool | k 2, stride 2 | (3, 8, 8) | True |
| Max-pool | k 3, stride 2 | (3, 7, 7) | True |
| Max-pool | k 2, stride 1 | (3, 15, 15) | True |

### 5.4 Output-size formula check
For input size 32, kernels 3 and 5, padding 0, 1 and 2 and strides 1, 2 and 3 (18 cases), the size from the code equalled the formula in every case ("All sizes match formula: True"). Full table: `results/output_size_formula.csv`.

| Kernel | Pad | Stride 1 | Stride 2 | Stride 3 |
|---|---|---|---|---|
| 3 | 0 | 30 | 15 | 10 |
| 3 | 1 | 32 | 16 | 11 |
| 3 | 2 | 34 | 17 | 12 |
| 5 | 0 | 28 | 14 | 10 |
| 5 | 1 | 30 | 15 | 10 |
| 5 | 2 | 32 | 16 | 11 |

### 5.5 Worked max-pooling example
The 4x4 matrix 1 to 16, pooled with a 2x2 window and stride 2, gives `[[6, 8], [14, 16]]`.

![Max-pool example](results/fig_maxpool_example.png)

---

## 6. Part 3: Kernel size, stride and padding
The NumPy functions were applied to a grayscale CIFAR-10 image (training image 25, class: bird).

### 6.1 Filters (3x3, padding 1)
| Filter | Kernel | Effect |
|---|---|---|
| Blur | all ones / 9 | Averages neighbours, smooths the image |
| Sharpen | centre 5, four neighbours -1 | Boosts differences between a pixel and its neighbours |
| Sobel-X | [[-1,0,1],[-2,0,2],[-1,0,1]] | Responds to vertical edges |
| Sobel-Y | [[-1,-2,-1],[0,0,0],[1,2,1]] | Responds to horizontal edges |

![Filters](results/02_filters_3x3.png)

**Observations**
- Blur removes noise and fine detail. Sharpen makes the noise and edges stronger.
- Sobel-X lights up the vertical outline around the eye and the right side of the head. Sobel-Y lights up the horizontal edges such as the beak. Early CNN layers learn filters like these.
- The darker or greyer frame around the blur and Sobel outputs comes from zero padding, because the border pixels are averaged with zeros.

### 6.2 Kernel size
Blur kernels of 3x3, 7x7, 11x11 and 15x15 (padding k//2, so the size stays 32x32).

![Blur sizes](results/03_blur_kernel_sizes.png)

**Observations:** a larger kernel averages a larger area, so the image gets smoother and loses more detail. At 15x15 only large light and dark regions remain. The zero-padded border also darkens more, because a bigger share of each window falls outside the image. A larger kernel sees more context (a larger receptive field), but costs more computation and parameters.

### 6.3 Stride and padding
Sobel-X kernel on the 32x32 image.

| Stride | Pad | Output |
|---|---|---|
| 1 | 0 | 30x30 |
| 1 | 1 | 32x32 |
| 2 | 1 | 16x16 |
| 4 | 1 | 8x8 |

![Stride and padding](results/04_stride_padding.png)

**Observations**
- Padding 0 shrinks the output by k - 1 = 2 pixels, and border pixels are used by fewer windows. Padding 1 with a 3x3 kernel keeps the size at 32x32 ("same" padding).
- A larger stride skips positions, so the output is smaller (16x16, then 8x8) and the picture becomes blocky and loses detail. Stride is a cheap way to downsample.

### 6.4 Max-pooling after convolution
The absolute Sobel-X edge map (32x32) was pooled with 2x2 and 4x4 windows, giving 16x16 and 8x8 maps that keep the strongest edge responses.

![Edges and pooling](results/05_edges_and_pooling.png)

---

## 7. Part 4: A basic CNN for CIFAR-10

### 7.1 Data preparation
| Step | Detail |
|---|---|
| Scaling | pixel values divided by 255 |
| Layout | channels first: (3, 32, 32) |
| Normalization | per-channel mean and std computed on the training set |
| Split | 45,000 train / 5,000 validation (from the original train set) / 10,000 test |
| Augmentation | random horizontal flip (training only) |

### 7.2 Architecture
![CNN architecture](results/fig_cnn_architecture.png)

| Layer | Output shape | Parameters |
|---|---|---|
| Conv 3x3, 3 to 32 | 32 x 32 x 32 | 896 |
| BatchNorm (32) | 32 x 32 x 32 | 64 |
| ReLU, MaxPool 2x2 | 32 x 16 x 16 | 0 |
| Conv 3x3, 32 to 64 | 64 x 16 x 16 | 18,496 |
| BatchNorm (64) | 64 x 16 x 16 | 128 |
| ReLU, MaxPool 2x2 | 64 x 8 x 8 | 0 |
| Conv 3x3, 64 to 128 | 128 x 8 x 8 | 73,856 |
| BatchNorm (128) | 128 x 8 x 8 | 256 |
| ReLU, MaxPool 2x2 | 128 x 4 x 4 | 0 |
| Flatten | 2048 | 0 |
| Linear 2048 to 256, ReLU, Dropout 0.3 | 256 | 524,544 |
| Linear 256 to 10 | 10 | 2,570 |
| **Total** | | **620,810** |

The first fully connected layer holds about 85% of all parameters, while the three convolution blocks together hold only about 15%. This is why replacing the flatten layer is a common way to shrink CNNs.

Why each layer: Conv extracts local patterns, BatchNorm stabilizes training, ReLU adds non-linearity, MaxPool reduces size, Dropout reduces overfitting, and the last Linear layer outputs 10 class scores.

### 7.3 Training setup
| Item | Value |
|---|---|
| Loss | cross-entropy |
| Optimizer | Adam, learning rate 1e-3 |
| Schedule | cosine annealing over 15 epochs |
| Batch size / epochs | 128 / 15 |
| Training time | 53 s on GPU |

### 7.4 Results
| Metric | Value |
|---|---|
| Train accuracy (epoch 15) | 0.903 |
| Validation accuracy (epoch 15) | 0.819 |
| **Test accuracy** | **0.8161** |
| Test loss | 0.5373 |
| Train - validation gap | 8.4 points |

![Training curves](results/06_training_curves.png)

![Train vs validation](results/fig_train_val_gap.png)

**Observations**
- Both losses fall steadily and training accuracy keeps rising, while validation loss flattens at about 0.52 from epoch 13. Validation accuracy levels off at about 82%, so there is mild overfitting (gap 8.4 points) but the validation loss does not rise.
- Test accuracy (81.61%) is close to validation accuracy (81.9%), so the validation set was a reliable guide.
- Per-epoch log: `results/training_log.csv`.

### 7.5 Per-class accuracy and confusion matrix
| Class | Test accuracy |
|---|---|
| cat | 0.641 |
| bird | 0.713 |
| dog | 0.744 |
| deer | 0.812 |
| airplane | 0.841 |
| horse | 0.853 |
| frog | 0.860 |
| truck | 0.893 |
| ship | 0.897 |
| automobile | 0.907 |

![Per-class accuracy](results/fig_per_class_accuracy.png)

![Confusion matrix](results/07_confusion_matrix.png)

**Observations (each class has 1000 test images)**
- Cat and dog are confused with each other most often: 144 cats were predicted as dog and 137 dogs as cat. Both are furry four-legged animals that look alike at 32x32.
- Bird (71.3%) is mixed with deer (61 images), airplane (56) and frog (51), probably because of similar backgrounds and small size.
- Vehicles are easiest (automobile 90.7%, ship 89.7%, truck 89.3%). Their main mistakes are between similar vehicles: 57 automobiles predicted as truck, 43 trucks as automobile, and about 41 to 42 airplane and ship images swapped.

### 7.6 Predictions, learned filters and feature maps
![Sample predictions](results/08_sample_predictions.png)

Twelve random test images with the predicted and true class (green title = correct, red = wrong).

![Layer 1 filters](results/09_layer1_filters.png)

The 32 learned 3x3 colour filters of the first layer, each scaled to 0-1 for display. Filters such as these detect colours and edges at different orientations, like the hand-made Sobel filters in Part 3.

![Feature maps](results/10_feature_maps.png)

The input image and eight feature maps after the first Conv, BatchNorm and ReLU. Each map shows where one filter responds strongly.

---

## 8. Part 5: Effect of kernel size, padding and stride on the CNN
Five designs trained for 8 epochs each with the same seed, optimizer and batch size.

| Config | Params | Val acc | Test acc | Time |
|---|---|---|---|---|
| k=3, same padding, max-pool (baseline) | 620,810 | 0.7968 | 0.7941 | 29 s |
| k=5, same padding, max-pool | 786,186 | 0.8028 | **0.8026** | 49 s |
| k=7, same padding, max-pool | 1,034,250 | 0.7974 | 0.7906 | 61 s |
| k=3, valid padding, max-pool | **227,594** | 0.7738 | 0.7850 | 16 s |
| k=3, same padding, stride-2 conv | 620,810 | 0.7508 | 0.7491 | **11 s** |

![Design comparison](results/11_design_comparison.png)

![Design comparison bars](results/fig_design_comparison_bars.png)

**Observations**
- **Kernel size:** k=5 gave the best test accuracy (80.26%, +0.85 points over k=3), but it needs 27% more parameters and takes 1.7 times longer. k=7 was no better than k=3 and has the most parameters (1.03 million). Since 3x3 kernels stacked in several layers already cover a large area, 3x3 is the most efficient choice.
- **Padding:** valid padding (no padding) lost 0.9 points of test accuracy but used 63% fewer parameters (227,594), because the feature maps shrink and the flattened vector becomes 512 instead of 2048 values. It also trained faster (16 s).
- **Pooling vs stride:** a stride-2 convolution has the same number of parameters as the baseline and is the fastest (11 s), but its test accuracy was 4.5 points lower (74.91% against 79.41%). Max-pooling clearly beat it here.
- With one seed and 10,000 test images (standard error about 0.4 points), differences below about 1 point, such as k=3 vs k=5, are not conclusive. The larger gaps (stride-2 conv, and the parameter and time savings) are reliable.
- The 8-epoch baseline (79.41%) is lower than the 15-epoch baseline in Part 4 (81.61%), because it was trained for fewer epochs.

---

## 9. Part 6: Saving the model and writing a model card
The weights were saved as `cifar10_basic_cnn.pt`. A model card, `MODEL_CARD.md`, was generated with `ModelCardData` (YAML metadata) and `ModelCard` (full card).

```yaml
datasets: [uoft-cs/cifar10]
language: en
library_name: pytorch
license: mit
metrics: [accuracy]
tags: [image-classification, cifar10, cnn]
```

The body records: architecture (3 x [Conv3x3, BatchNorm, ReLU, MaxPool2x2] with 32, 64 and 128 channels, then FC(256), Dropout(0.3) and FC(10)), 620,810 parameters, training data and preprocessing, Adam with a cosine schedule for 15 epochs, **test accuracy 0.8161 and test loss 0.5373**, and the limitations (learning and demonstration only, works only for 32x32 images of the 10 CIFAR-10 classes, cat, dog and bird are weakest, and no fairness or robustness evaluation was done).

Pushing the model to the Hub is optional and needs a free account and a write token. A token must never be pasted into code or committed to Git.

---

## 10. Summary, conclusion and limitations

### Conclusions
1. The Hugging Face Hub gives easy access to datasets and models. `load_dataset` handled downloading, caching, slicing and streaming, and model cards document a model's data, use and limits.
2. The NumPy convolution and max-pooling match PyTorch for all strides and paddings tested (8 of 8 checks).
3. The output-size formula `floor((n + 2p - k)/s) + 1` was verified in all 18 cases: padding preserves size, stride downsamples and larger kernels see more context.
4. A basic 3-block CNN reached **81.61% test accuracy** on CIFAR-10 with 620,810 parameters. Cat (64.1%), bird (71.3%) and dog (74.4%) were the hardest classes, and vehicles the easiest (about 89 to 91%).
5. 3x3 kernels were the most efficient. Valid padding saved 63% of the parameters at a cost of about 0.9 points, and max-pooling clearly beat a stride-2 convolution (by 4.5 points).

### Limitations
- A single seed was used, and the Part 5 comparisons used only 8 epochs, so differences below about 1 point are not conclusive.
- No data augmentation other than horizontal flips, no hyperparameter tuning and a small CNN, so the accuracy is well below what deeper models reach on CIFAR-10.
- Cat/dog confusion is the main error source. More augmentation, a deeper network or more epochs could be tried to reduce it.

---

## 11. How to run
1. Run `del_lab_2.py` (or open the Colab link at the top).
2. Runtime > Change runtime type > T4 GPU.
3. Run all cells from top to bottom. The first cell installs `datasets` and `huggingface_hub`, and the dataset downloads automatically.

---

## 12. Glossary
| Term | Meaning |
|---|---|
| Kernel / filter | Small grid of weights that slides over the input |
| Stride | Number of pixels the kernel moves each step |
| Padding | Extra border (zeros) added around the input |
| Receptive field | Region of the input that one output value depends on |
| Pooling | Downsampling by taking a summary (here the maximum) of each window |
| Feature map | Output of one filter applied to an input |
| BatchNorm | Normalizes layer outputs per batch to stabilize training |
| Model card | README of a model: metadata, description, use and limits |
