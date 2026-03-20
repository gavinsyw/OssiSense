import argparse
from pathlib import Path

import cv2
import numpy as np
import pytorch_lightning as pl
import torch

from config.config_utils import load_config
from data.datamodule import CTImageDataModule
from models.lightning_model import LitModel


def _resolve_test_folder(input_arg: str, data_root: Path) -> str:
    # Primary path: folder key under data_root (e.g., "b1")
    candidate = data_root / input_arg
    if candidate.is_dir():
        return input_arg

    # Secondary path: user passed an explicit folder path.
    input_path = Path(input_arg)
    if input_path.is_dir():
        return input_path.name

    raise ValueError(
        f"Cannot resolve test folder from '{input_arg}'. "
        f"Expected either a folder name under '{data_root}' or a valid folder path."
    )


def run_prediction(config, checkpoint_path: str, test_folder: str):
    data_module = CTImageDataModule(
        data_config=config.data,
        batch_size=config.training.batch_size,
        num_workers=config.training.num_workers,
        test_folders=[test_folder],
    )

    model = LitModel(config)
    ckpt_path_for_trainer = checkpoint_path
    # Support both full Lightning checkpoints and plain {'state_dict': ...} files.
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "pytorch-lightning_version" not in ckpt:
        state_dict = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict)
        ckpt_path_for_trainer = None

    trainer = pl.Trainer(
        accelerator="auto",
        devices="auto",
        logger=False,
        enable_checkpointing=False,
    )

    predictions = trainer.predict(model, datamodule=data_module, ckpt_path=ckpt_path_for_trainer)
    prefixes = getattr(data_module.test_dataset, "prefixes", [])
    return predictions, prefixes


def save_predictions(predictions, prefixes, output_dir: Path):
    pred_real_dir = output_dir / "Predicted_Real"
    pred_imag_dir = output_dir / "Predicted_Imaginary"
    pred_real_dir.mkdir(parents=True, exist_ok=True)
    pred_imag_dir.mkdir(parents=True, exist_ok=True)

    sample_idx = 0
    for pred_dict in predictions:
        pred_tensor = pred_dict["prediction"].cpu().numpy()  # [B, 2, H, W]
        for batch_idx in range(pred_tensor.shape[0]):
            prefix = prefixes[sample_idx] if sample_idx < len(prefixes) else str(sample_idx)
            pred_real = (pred_tensor[batch_idx, 0] * 255).clip(0, 255).astype(np.uint8)
            pred_imag = (pred_tensor[batch_idx, 1] * 255).clip(0, 255).astype(np.uint8)
            cv2.imwrite(str(pred_real_dir / f"{prefix}.png"), pred_real)
            cv2.imwrite(str(pred_imag_dir / f"{prefix}.png"), pred_imag)
            sample_idx += 1

    print(f"Saved {sample_idx} predictions to '{output_dir}'.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (.ckpt).")
    parser.add_argument(
        "--config",
        type=str,
        default="predict",
        help="Config name in configs/ (without .yaml).",
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Test folder key (e.g., b1) or explicit test folder path.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Optional output root; defaults to data_path/<test_folder>.",
    )
    args = parser.parse_args()

    config = load_config("configs", env=args.config)
    data_root = Path(config.data.data_path)
    test_folder = _resolve_test_folder(args.input_dir, data_root)

    predictions, prefixes = run_prediction(config, args.checkpoint, test_folder)
    if not predictions:
        raise RuntimeError(f"No predictions produced for folder '{test_folder}'.")

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = data_root / test_folder
    output_dir.mkdir(parents=True, exist_ok=True)

    save_predictions(predictions, prefixes, output_dir)


if __name__ == "__main__":
    main()