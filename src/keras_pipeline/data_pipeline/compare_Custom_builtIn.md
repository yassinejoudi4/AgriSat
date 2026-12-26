# Data loading comparison

Batch 32, image size 64x64, split 80/20, seed 42, augmentation: flip, rotation, zoom.

| Method | Train images | Time per epoch (s) | Images/s |
|---|---|---|---|
| built-in | 4800 | 2.55 | 1881 |
| custom | 4800 | 6.56 | 731 |
| built-in | 4800 | 4.40 | 1092 |
