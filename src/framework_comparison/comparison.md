# Keras vs PyTorch

<!-- metrics:start -->
## Validation metrics

![accuracy (zoomed axis)](figures/accuracy.png)

![precision (zoomed axis)](figures/precision.png)

![recall (zoomed axis)](figures/recall.png)

![f1 (zoomed axis)](figures/f1.png)

![auc (zoomed axis)](figures/auc.png)

![val_loss](figures/val_loss.png)
<!-- metrics:end -->

<!-- errors:start -->
## Validation errors
| Model | Keras FP | Keras FN | PyTorch FP | PyTorch FN |
|---|---|---|---|---|
| M1_baseline | 1 | 15 | 4 | 1 |
| M2_dense | 2 | 9 | 3 | 4 |
| M3_batchnorm | 3 | 0 | 9 | 0 |
| M4_bn_dense | 2 | 0 | 0 | 0 |
| M5_deeper | 0 | 2 | 0 | 2 |

![False positives](figures/fp.png)

![False negatives](figures/fn.png)
<!-- errors:end -->

<!-- curves:start -->
## Learning curves

![Loss curves](figures/loss_curves.png)
<!-- curves:end -->

<!-- cost:start -->
## Training cost

Keras counts BatchNorm statistics as parameters, PyTorch does not.

![Parameters](figures/params.png)

![Training time (s)](figures/train_time_s.png)

![Best epoch](figures/best_epoch.png)
<!-- cost:end -->

<!-- test:start -->
## Test results (selected models)
| Framework | Model | Accuracy | Precision | Recall | F1 | FP | FN |
|---|---|---|---|---|---|---|---|
| Keras | M4_bn_dense | 0.9989 | 0.9979 | 1.0000 | 0.9989 | 1 | 0 |
| PyTorch | M4_bn_dense | 0.9989 | 0.9977 | 1.0000 | 0.9989 | 1 | 0 |

Test images differ between frameworks: small gaps are not conclusive.
<!-- test:end -->
