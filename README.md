# Pneumonia detection on PneumoniaMNIST: small CNN vs. logistic regression

A small learning project: classify 28x28 pediatric chest X-rays as **normal** or **pneumonia**.

> **Not for clinical use.** This is a student exercise on tiny, downscaled images. It has not been validated for any medical purpose.

## Data

[PneumoniaMNIST](https://medmnist.com/) (MedMNIST v2, CC BY 4.0), using its official splits:

| Split | Images | Normal | Pneumonia |
|---|---|---|---|
| Train | 4708 | 1214 | 3494 |
| Validation | 524 | 135 | 389 |
| Test | 624 | 234 | 390 |

## Method

- **Baseline:** logistic regression on the 784 raw pixels. `C` chosen from {0.001, 0.01, 0.1, 1} by validation loss.
- **CNN:** three blocks of (3x3 convolution, ReLU, 2x2 max pooling) with 16, 32 and 64 channels, then a 64-unit layer with dropout 0.5 and one output. 60,289 parameters.
- **Training:** Adam (learning rate 0.001), batch size 64, binary cross-entropy, 30 epochs, keeping the epoch with the lowest validation loss.
- **Evaluation:** threshold 0.5. The test set played no part in training or in choosing `C` or the epoch.

No data augmentation, class weighting or threshold tuning.

## Test results

Pneumonia is the positive class. **Sensitivity** is the share of pneumonia cases caught; **specificity** is the share of normal cases correctly cleared.

| Model | Accuracy | Sensitivity | Specificity |
|---|---|---|---|
| Always predict pneumonia | 0.625 | 1.000 | 0.000 |
| Logistic regression | 0.845 | 0.982 | 0.615 |
| CNN, seed 0 | 0.859 | 0.990 | 0.641 |
| CNN, mean ± std of 5 seeds | 0.859 ± 0.007 | 0.987 ± 0.004 | 0.646 ± 0.024 |

| Logistic regression | CNN (seed 0) |
|---|---|
| ![Baseline confusion matrix](results/confusion_baseline.png) | ![CNN confusion matrix](results/confusion_cnn.png) |

## What the results say

- The CNN is **only slightly better** than logistic regression: 9 more correct images out of 624 with seed 0. With a test set this small, I would not claim the difference is significant.
- Both models catch almost all pneumonia cases but **wrongly flag over a third of normal X-rays**. That is a serious weakness.
- Likely contributors, not tested here: the training data is 74% pneumonia, the threshold was left at 0.5, and the test set comes from a separate part of the source data than train and validation.

## Limitations

- 28x28 images lose most of the detail a radiologist would use.
- One dataset of pediatric patients from a single medical center; nothing is known about performance elsewhere.
- The standard deviation covers training randomness only, not the uncertainty from the small test set.
- The best CNN epoch was often close to the 30-epoch limit, and the best `C` was the largest value tried, so neither model is fully tuned.

## Run it

Tested with Python 3.11 on CPU.

```bash
pip install -r requirements.txt
mkdir data
curl -L -o data/pneumoniamnist.npz "https://zenodo.org/records/10519652/files/pneumoniamnist.npz?download=1"
python train.py
```

The output of my run is in [results/test_results.txt](results/test_results.txt). Exact numbers can differ slightly on other machines.

## References

- Yang et al., "MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification", *Scientific Data*, 2023.
- Kermany et al., "Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning", *Cell*, 2018.
