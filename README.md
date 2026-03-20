# OssiSense: Towards Seeing Bones at Radio Frequency

This repository contains the neural network pipeline for **OssiSense**, a microwave computed tomography system that images 2D cross-sections of bones through flesh at mm-resolution. OssiSense operates at 5--6 GHz and combines a novel penetration-based synthetic aperture (PSAR) algorithm with a U-Net-based diffraction artifact removal network featuring multi-frequency fusion.

## Paper

> **Towards Seeing Bones at Radio Frequency**
> Yiwen Song, Hongyang Li, Kuang Yuan, Ran Bi, and Swarun Kumar
> Carnegie Mellon University

If you use this code in your research, please cite:

```bibtex
@inproceedings{song2025ossisense,
  title     = {Towards Seeing Bones at Radio Frequency},
  author    = {Song, Yiwen and Li, Hongyang and Yuan, Kuang and Bi, Ran and Kumar, Swarun},
  year      = {2025}
}
```

## Overview

OssiSense addresses two key challenges in microwave CT imaging:

1. **Large antenna aperture** -- A penetration-based synthetic aperture algorithm creates synthetic needle-like apertures to improve imaging resolution beyond the physical wavelength limit.
2. **Microwave diffraction** -- A U-Net neural network with multi-frequency fusion learns to remove structured diffraction artifacts (Poisson spots, diffraction fringes) from recovered propagation constant maps.

The neural network takes diffraction-contaminated propagation constant maps (real and imaginary parts) recovered by the PSAR algorithm as input, and outputs clean reconstructions. Multi-frequency fusion averages encoder embeddings from different sub-band inputs at the bottleneck and skip connections, suppressing frequency-dependent artifacts while preserving structural information.

## Repository Structure

```
OssiSense/
├── configs/                  # YAML configuration files
│   ├── default.yaml          # Default training config
│   ├── predict.yaml          # Prediction config
│   ├── pretrain.yaml         # Pretraining config
│   ├── finetune.yaml         # Fine-tuning config
│   ├── loo_cv.yaml           # Leave-one-out cross-validation config
│   └── test.yaml             # Testing config
├── checkpoints/              # Model checkpoints
│   └── example_ckpt_b1.ckpt  # Example checkpoint (trained with b1 held out)
├── src/
│   ├── models/
│   │   ├── network.py        # U-Net with multi-frequency fusion
│   │   ├── lightning_model.py # PyTorch Lightning model wrapper
│   │   ├── loss.py           # Weighted L1 + SSIM loss
│   │   ├── metrics.py        # SSIM, PSNR, RMSE metrics
│   │   └── compare_metrics.py# Image-based evaluation on saved predictions
│   ├── data/
│   │   ├── dataset.py        # Dataset class (multi-freq & pretrain modes)
│   │   ├── datamodule.py     # PyTorch Lightning data module
│   │   ├── split_data.py     # Utility to split raw data by prefix
│   │   └── cleanup_gt_files.py # Remove redundant GT images
│   ├── config/
│   │   └── config_utils.py   # Config loader (OmegaConf)
│   ├── train.py              # Training entry point
│   ├── predict.py            # Single-folder prediction entry point
│   └── leave_one_out_cv.py   # Automated leave-one-out cross-validation
├── run_predictions.py        # Batch prediction across multiple folders
├── requirements.txt          # Python dependencies
└── README.md
```

## Installation

### Prerequisites

- Python 3.9+
- (Optional) NVIDIA GPU with CUDA support for accelerated training and inference

### Setup

1. Clone the repository:

```bash
git clone https://github.com/<your-username>/OssiSense.git
cd OssiSense
```

2. (Recommended) Create a virtual environment:

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

3. Install PyTorch with the appropriate CUDA version for your system by following the instructions at [pytorch.org](https://pytorch.org/get-started/locally/).

4. Install the remaining dependencies:

```bash
pip install -r requirements.txt
```

## Dataset

**The dataset is not included in this repository due to its large size.** Please contact the authors to request access to the dataset.

Once obtained, place the dataset under the `dataset/` directory. The expected structure is:

```
dataset/
└── data_public/
    ├── b1/
    │   ├── GT_Real/             # Ground truth (real part), 64x64 grayscale PNGs
    │   ├── GT_Imaginary/        # Ground truth (imaginary part)
    │   ├── Recovered_Real/      # PSAR-recovered input (real part), named <prefix>_freq<N>.png
    │   └── Recovered_Imaginary/ # PSAR-recovered input (imaginary part)
    ├── b2/
    ├── ...
    ├── c1/
    ├── s1/
    └── ...
```

Each subfolder (e.g., `b1`, `c1`, `s1`) represents one tissue sample. The prefixes `b`, `c`, and `s` correspond to different anatomical categories (forearm bone, rib/coccyx, and spine, respectively). Inside each sample folder:

- **GT_Real / GT_Imaginary**: Ground truth propagation constant maps (real and imaginary parts) as 64x64 grayscale PNG images.
- **Recovered_Real / Recovered_Imaginary**: PSAR-recovered images at multiple frequencies, named `<prefix>_freq<N>.png` where `N` is the frequency index.

## Usage

### Running Predictions with a Pretrained Checkpoint

To run inference on a single test folder using the provided example checkpoint:

```bash
cd src
python predict.py \
    --checkpoint ../checkpoints/example_ckpt_b1.ckpt \
    --input_dir b1 \
    --config predict
```

- `--checkpoint`: Path to the model checkpoint file.
- `--input_dir`: Name of the test folder under the data path (e.g., `b1`), or an explicit folder path.
- `--config`: Config name in `configs/` (without `.yaml`). Defaults to `predict`.
- `--output_dir`: (Optional) Output directory for predictions. Defaults to `<data_path>/<test_folder>/`.

Predicted images will be saved as `Predicted_Real/` and `Predicted_Imaginary/` inside the output directory.

### Training

To train the model from scratch:

```bash
cd src
python train.py --config default
```

To train with a specific folder held out as validation (for cross-validation):

```bash
python train.py --config default --single-folder b1
```

To train separate models for all folders (automated cross-validation):

```bash
python train.py --config default --all-folders
```

Training logs are tracked via [Weights & Biases](https://wandb.ai/). You can run `wandb login` before training to enable logging, or set `offline: True` in the config.

### Leave-One-Out Cross-Validation

To run automated leave-one-out cross-validation with per-fold training, prediction, and evaluation:

```bash
cd src
python leave_one_out_cv.py --config loo_cv
```

Optional flags:

- `--max-folds N`: Limit the number of folds (useful for quick smoke tests).
- `--test-folders b1,b2`: Run only specific test folds.
- `--max-epochs N`: Override the number of training epochs.

Results are saved to CSV files as specified in the config (`results/loo_cv/`).

### Evaluating Predictions

To compare predicted images against ground truth:

```bash
cd src
python -m models.compare_metrics <path_to_folder_or_parent>
```

This computes SSIM, PSNR, L1, and RMSE between `Predicted_Real/Imaginary` and `GT_Real/Imaginary` for each sample folder.

## Configuration

All experiment settings are managed through YAML files in `configs/`. Key parameters include:

| Parameter | Description |
|---|---|
| `data.data_path` | Path to the dataset root |
| `data.img_width/height` | Image dimensions (default: 64x64) |
| `data.augment_freq` | Number of frequencies to randomly sample per training step |
| `training.max_epochs` | Maximum training epochs |
| `training.batch_size` | Batch size |
| `training.learning_rate` | Learning rate for AdamW optimizer |
| `network.hidden_channels` | U-Net encoder channel widths per level |
| `network.kernel_sizes` | Convolution kernel sizes per level |
| `loss.alpha` | Weight for L1 loss vs. SSIM loss |
| `freeze.*` | Freeze specific network components during fine-tuning |

## Contact

For questions about the code, dataset requests, or the paper, please contact the corresponding author [Yiwen Song](https://gavinsyw.github.io).
