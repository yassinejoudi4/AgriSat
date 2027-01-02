# AgriSat: Agricultural Land Detection from Satellite Imagery

End-to-end **Deep Learning** and **Computer Vision** project in **Python**: binary **image classification** of satellite imagery **(agricultural vs. non-agricultural) using Convolutional Neural Networks (CNN)** with **TensorFlow/Keras** and **PyTorch**. It covers **data pipelines**, **data augmentation**, **GPU training (CUDA)**, **model evaluation** and **benchmarking**, and **model inference** through a **Gradio** web app.

## Demo

**Mixed area (agricultural and non-agricultural)**
![Mixed area](assets/agrisat_mixed.png)

**Urban area**
![Urban area](assets/agrisat_urban.png)

**Agricultural area**
![Agricultural area](assets/agrisat_agricultural.png)


## Highlights
- 6,000 images, 2 classes, 70/15/15 train/validation/test split (seed 42)
- 5 custom CNN architectures, each implemented in both frameworks
- Data augmentation (flips, rotation, zoom), early stopping, model checkpointing, GPU training (CUDA, RTX 3050)
- Selected model (M4, ~110K parameters): **99% test accuracy** in both Keras and PyTorch
- Tiled inference on larger images with a heatmap

## Installation
Tested on WSL2 (Ubuntu) with Python 3.11.

```bash
git clone https://github.com/yassinejoudi4/AgriSat.git
cd AgriSat
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install "tensorflow[and-cuda]==2.18.0"   # optional: TensorFlow on NVIDIA GPU
```

## Usage
All commands run from the project root.

```bash
# 1. Data
python src/data_ingestion/download_data.py
python src/data_exploration/explore_data.py

# 2. Training (overwrites checkpoints and reports)
python src/keras_pipeline/training/training.py
python src/pytorch_pipeline/training/training.py

# 3. Framework comparison
python src/framework_comparison/scripts/main.py

# 4. Inference (trained checkpoints are included)
python src/inference/predict.py "path/to/image.png"
python src/inference/app.py     # then open http://127.0.0.1:7860
```

## Models
All use 3x3 convolutions, ReLU, max pooling, global average pooling and a single output.

| Model | Architecture |
|---|---|
| M1_baseline | 3 conv blocks (32, 64, 128) |
| M2_dense | M1 + Dense 64 + Dropout 0.4 |
| M3_batchnorm | M1 + Batch Normalization |
| M4_bn_dense | M3 + Dense 128 + Dropout 0.4 |
| M5_deeper | 4 conv blocks (32 to 256) + Batch Normalization |

Training: Adam (0.001), binary cross-entropy, batch 32, 64x64 images, up to 8 epochs, patience 4. Best epoch chosen on validation loss, best model on validation F1-score.

## Results
### Validation (900 images)

| Model | Keras F1 | PyTorch F1 | Keras errors | PyTorch errors |
|---|---|---|---|---|
| M1_baseline | 98.13% | 99.45% | 16 | 5 |
| M2_dense | 98.73% | 99.22% | 11 | 7 |
| M3_batchnorm | 99.66% | 99.01% | 3 | 9 |
| M4_bn_dense | 99.77% | 100.00% | 2 | 0 |
| M5_deeper | 99.77% | 99.78% | 2 | 2 |

### Test (900 images, selected model only)

| Framework | Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Keras | M4_bn_dense | 99.89% | 99.79% | 100% | 99.89% |
| PyTorch | M4_bn_dense | 99.89% | 99.77% | 100% | 99.89% |

Full report with curves: [comparison.md](src/framework_comparison/comparison.md)

### Data loading speed (images/s)

| Framework | Built-in loader | Custom loader |
|---|---|---|
| Keras (`tf.data` / generator) | 2068 | 755 |
| PyTorch (`ImageFolder` / `Dataset`) | 281 | 136 |

Compare loaders within a framework only: the two benchmarks were not run under controlled, identical conditions.

## Example

```bash
python src/inference/predict.py "my_image.png"
```

The image is split into 64x64 tiles. For each of the 10 models, the output gives the class, the mean "agricultural" probability and the share of agricultural tiles. See [predict.md](src/inference/predict.md).

## Project structure

```text
src/
├── data_ingestion/         # dataset download
├── data_exploration/       # sorting and visualization
├── keras_pipeline/         # data, models, training, evaluation, reports, checkpoints
├── pytorch_pipeline/       # same organization
├── framework_comparison/   # Keras vs PyTorch report
└── inference/              # prediction script and Gradio app
```

## Limitations
- Scores come from a single dataset and a single seed: small gaps between models or frameworks are not significant.
- The test images differ between Keras and PyTorch.
- Images from another source or zoom level can make the models disagree (domain shift).
- Possible near-duplicate images between splits have not been checked.
- Overfitting risk: the dataset is small and its images look alike. Informal tests on a few external images gave correct predictions, but this is not a systematic evaluation.
