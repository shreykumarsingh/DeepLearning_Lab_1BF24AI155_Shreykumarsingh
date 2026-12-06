
# Program 3: Residual CNNs, BatchNorm, Augmentation and Transfer Learning on CIFAR-10

**Name:** Shrey Kumar Singh
**USN:** 1BF24AI155
**College:** B.M.S. College of Engineering, Bangalore
**Department:** AIML
**Subject:** Deep Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1Tbtm0xXoQVSRY-vYj0lkv65c11u_T2SJ?usp=sharing)
---

## 1. Aim
To use CNNs on CIFAR-10 to:
- visualise data augmentation,
- compare plain and residual CNNs of increasing depth (9, 21 and 39 layers),
- study the effect of BatchNorm and data augmentation,
- compare frozen, partially fine-tuned and scratch-trained models using transfer learning (MobileNetV2),
- interpret the models with feature maps and Grad-CAM.

## 2. Setup
| Item | Details |
|---|---|
| Dataset | CIFAR-10: 45,000 train / 5,000 validation / 10,000 test images |
| Models | Plain and residual CNNs (BatchNorm, ReLU); pretrained MobileNetV2 |
| Framework | PyTorch |
| Platform | Google Colab (GPU, mixed precision) |
| Random seed | 0 for all experiments |

**How to run:** run `code.py` (or open the Colab notebook via the badge above, select **Runtime → Change runtime type → GPU**,
then click **Runtime → Run all**).

## 3. Repository contents
```
lab_program_3/
├── README.md
├── code.py
└── results/
```
---

## 4. Part A: Data Augmentation
Each training image is randomly flipped horizontally and shifted by up to ±4 pixels (reflection padding). Shown below are the original images and 5 random augmentations of each.

**Output:**
![Part A output](results/A_augmentation_samples.png)

**Observations**
- Augmentation creates realistic variations of each image without changing its class.
- This increases the effective data diversity and acts as a regulariser against overfitting.

---

## 5. Part B: Plain vs Residual CNN at Different Depths
Plain and residual CNNs with 9, 21 and 39 conv layers, trained for 10 epochs with Adam and cosine learning-rate decay. The plain and residual versions have identical parameter counts, because the skip connections are identity mappings.

**Output:**
![Part B depth comparison](results/B_depth_comparison.png)

| Model | Params | Train | Val | Test | Time |
|---|---|---|---|---|---|
| Plain-9L | 400,810 | 87.47 | 86.24 | 86.03 | 40 s |
| Residual-9L | 400,810 | 86.29 | 85.72 | 85.16 | 41 s |
| Plain-21L | 1,176,746 | 84.19 | 83.68 | 82.92 | 91 s |
| Residual-21L | 1,176,746 | 89.34 | 87.76 | **87.16** | 95 s |
| Plain-39L | 2,340,650 | 63.73 | 65.14 | 65.23 | 170 s |
| Residual-39L | 2,340,650 | 88.24 | 86.70 | 85.87 | 179 s |

**Observations**
- Plain networks get worse as they get deeper (86.0% → 82.9% → 65.2%). Plain-39L underfits even the training data, which is the degradation problem.
- Residual connections fix this with no extra parameters. Residual-39L beats Plain-39L by about 20 points, and Residual-21L is the best model.
- At 9 layers, skip connections give no benefit, so they help only once the network is deep.
- The first-layer gradient norm of Plain-39L was not smaller than the others, so the failure is better explained by hard optimisation than by simple vanishing gradients.

### BatchNorm and Augmentation Ablation (21-layer nets)

**Output:**
![Part B ablation](results/B_bn_aug_ablation.png)

| Model | Setting | Train | Val | Test | Gap |
|---|---|---|---|---|---|
| Plain-21L | BN + Aug (full) | 84.19 | 83.68 | 82.92 | 0.5 |
| Plain-21L | No BN | 10.04 | 9.68 | 10.00 | 0.4 |
| Plain-21L | No Aug | 91.82 | 82.84 | 82.78 | 9.0 |
| Residual-21L | BN + Aug (full) | 89.34 | 87.76 | **87.16** | 1.6 |
| Residual-21L | No BN | 79.93 | 79.20 | 78.98 | 0.7 |
| Residual-21L | No Aug | 98.76 | 86.90 | 85.43 | 11.9 |

**Observations**
- Without BatchNorm the plain network cannot train at all (loss stuck at 2.303, chance level). The residual network still trains but loses about 8 points, so skips make training more robust but BatchNorm is still essential.
- Without augmentation, Residual-21L overfits (98.8% train vs 85.4% test). Augmentation shrinks the gap and improves test accuracy.

---

## 6. Part C: Transfer Learning with MobileNetV2
A pretrained MobileNetV2 (ImageNet) was fine-tuned on a 5,000-image CIFAR-10 subset, with images upsampled to 224×224. A residual CNN trained from scratch on the same 5,000 images is the reference.

**Output:**
![Part C output](results/C_transfer_results.png)

| Config | Trainable params | Val | Test | Time |
|---|---|---|---|---|
| Frozen (head only) | 12,810 | 84.2 | 83.91 | 20 s |
| Partial FT (last 2 blocks) | 898,890 | 86.2 | 85.70 | 20 s |
| Partial FT (last 5 blocks) | 1,694,154 | 89.7 | **89.26** | 23 s |
| Scratch residual CNN | 1,176,746 | 79.3 | 75.36 | 41 s |

**Observations**
- A frozen pretrained backbone with only 12.8k trainable parameters beats the scratch CNN by about 8 points.
- Unfreezing more layers improved accuracy step by step, and fine-tuning the last 5 blocks beat the scratch model by about 14 points.
- Pretrained features transfer well, which matters most when labelled data is limited.
- The scratch CNN uses 32×32 inputs while MobileNetV2 uses 224×224, so the comparison is not perfectly like-for-like.

---

## 7. Part D: Feature Maps and Grad-CAM

### Feature maps
Feature maps of a test image (airplane) from each stage of the plain CNN and the residual CNN.

![Feature maps: plain CNN](results/D_feature_maps_plain.png)
![Feature maps: residual CNN](results/D_feature_maps_residual.png)

### Grad-CAM
Grad-CAM heatmaps for one test image from each of 8 classes. Green titles are correct predictions and red titles are wrong ones.

![Grad-CAM: plain vs residual CNN](results/D_gradcam_scratch.png)
![Grad-CAM: frozen vs fine-tuned MobileNetV2](results/D_gradcam_pretrained.png)

**Observations**
- Early layers respond to low-level patterns such as edges and colour, while deeper layers give more abstract, class-related responses.
- Grad-CAM shows which regions drive each prediction.
---

## 8. Conclusion
1. Plain CNNs degrade with depth (86.0% at 9 layers to 65.2% at 39), while residual CNNs stay trainable at no extra parameter cost. Residual-21L was the best scratch model (87.16%).
2. BatchNorm is essential for trainability, since the plain 21-layer net fails completely without it.
3. Augmentation reduces overfitting: without it the train/test gap rises from 1.6 to 11.9 points for Residual-21L.
4. With limited data, transfer learning clearly wins. Fine-tuning the last 5 MobileNetV2 blocks reached 89.26% against 75.36% for a scratch CNN on the same 5,000 images.
5. Results use a single seed and 10 epochs, so small differences (such as Plain vs Residual at 9 layers) may be within noise.
