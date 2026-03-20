import argparse
import csv
from pathlib import Path
from statistics import mean, pstdev
from typing import Dict, List

import cv2
import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
import wandb

from config.config_utils import load_config
from data.datamodule import CTImageDataModule
from models.compare_metrics import compare_folder
from models.lightning_model import LitModel


def discover_folders(data_path: Path) -> List[str]:
    folders = []
    for folder in sorted(data_path.glob("*")):
        if not folder.is_dir():
            continue
        required = [
            folder / "GT_Real",
            folder / "GT_Imaginary",
            folder / "Recovered_Real",
            folder / "Recovered_Imaginary",
        ]
        if all(x.is_dir() for x in required):
            folders.append(folder.name)
    return folders


def group_by_category(folders: List[str], categories: List[str]) -> Dict[str, List[str]]:
    grouped = {c: [] for c in categories}
    for folder in folders:
        category = folder[0].lower()
        if category in grouped:
            grouped[category].append(folder)
    for c in categories:
        grouped[c] = sorted(grouped[c])
    return grouped


def select_validation_folders(
    test_folder: str, grouped_folders: Dict[str, List[str]], categories: List[str]
) -> List[str]:
    test_category = test_folder[0].lower()
    selected = []
    for category in categories:
        candidates = [f for f in grouped_folders.get(category, []) if f != test_folder]
        if not candidates:
            raise ValueError(
                f"Cannot select validation folder for category '{category}' "
                f"when test folder is '{test_folder}'."
            )
        selected.append(candidates[0])

    if not any(v[0].lower() == test_category for v in selected):
        raise ValueError(
            f"Validation folders {selected} do not include test category '{test_category}'."
        )
    return selected


def to_float_dict(metrics: Dict) -> Dict[str, float]:
    out = {}
    for key, value in metrics.items():
        if isinstance(value, torch.Tensor):
            out[key] = float(value.item())
        elif isinstance(value, (int, float)):
            out[key] = float(value)
    return out


def write_fold_csv(path: Path, rows: List[Dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return

    all_keys = set()
    for row in rows:
        all_keys.update(row.keys())
    fieldnames = sorted(all_keys)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def compute_summary_rows(rows: List[Dict], categories: List[str]) -> List[Dict]:
    if not rows:
        return []

    numeric_keys = set()
    for row in rows:
        for key, value in row.items():
            if isinstance(value, (int, float)):
                numeric_keys.add(key)
    numeric_keys = sorted(k for k in numeric_keys if k.startswith("test_"))

    summary_rows = []
    scopes = [("overall", rows)]
    for category in categories:
        subset = [r for r in rows if str(r.get("test_category", "")).lower() == category]
        scopes.append((f"category_{category}", subset))

    for scope_name, scope_rows in scopes:
        if not scope_rows:
            continue
        for key in numeric_keys:
            values = [float(r[key]) for r in scope_rows if key in r]
            if not values:
                continue
            summary_rows.append(
                {
                    "scope": scope_name,
                    "metric": key,
                    "count": len(values),
                    "mean": mean(values),
                    "std": pstdev(values) if len(values) > 1 else 0.0,
                    "min": min(values),
                    "max": max(values),
                }
            )
    return summary_rows


def write_summary_csv(path: Path, rows: List[Dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["scope", "metric", "count", "mean", "std", "min", "max"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(summary_rows: List[Dict]):
    print("\n=== Leave-One-Out Summary ===")
    for row in summary_rows:
        if row["metric"] in {"test_loss", "test_psnr", "test_ssim", "test_rmse"}:
            print(
                f"{row['scope']:>12} | {row['metric']:<10} | "
                f"mean={row['mean']:.4f} std={row['std']:.4f} n={row['count']}"
            )


def save_predictions(predictions: List[Dict], prefixes: List[str], output_dir: Path):
    pred_real_dir = output_dir / "Predicted_Real"
    pred_imag_dir = output_dir / "Predicted_Imaginary"
    pred_real_dir.mkdir(parents=True, exist_ok=True)
    pred_imag_dir.mkdir(parents=True, exist_ok=True)

    sample_idx = 0
    for batch_dict in predictions:
        pred_tensor = batch_dict["prediction"].cpu()
        for i in range(pred_tensor.shape[0]):
            prefix = prefixes[sample_idx] if sample_idx < len(prefixes) else str(sample_idx)
            real_img = (pred_tensor[i, 0].numpy() * 255).clip(0, 255).astype(np.uint8)
            imag_img = (pred_tensor[i, 1].numpy() * 255).clip(0, 255).astype(np.uint8)
            cv2.imwrite(str(pred_real_dir / f"{prefix}.png"), real_img)
            cv2.imwrite(str(pred_imag_dir / f"{prefix}.png"), imag_img)
            sample_idx += 1

    print(f"Saved {sample_idx} prediction images to {output_dir}")


def run_fold(config, test_folder: str, val_folders: List[str], train_folders: List[str]) -> Dict:
    dm = CTImageDataModule(
        data_config=config.data,
        batch_size=config.training.batch_size,
        num_workers=config.training.num_workers,
    )
    dm.train_folders = train_folders
    dm.val_folders = val_folders
    dm.test_folders = [test_folder]
    dm.val_path = Path(config.data.val_data_path)

    model = LitModel(config)
    fold_ckpt_dir = Path(config.cv.checkpoint_root) / test_folder
    fold_ckpt_dir.mkdir(parents=True, exist_ok=True)
    # Ensure one-checkpoint policy per fold across reruns.
    for old_ckpt in fold_ckpt_dir.glob("*.ckpt"):
        old_ckpt.unlink()

    checkpoint_callback = ModelCheckpoint(
        dirpath=str(fold_ckpt_dir),
        filename="best-{epoch:03d}-{val_loss:.4f}",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        save_last=False,
    )

    trainer = pl.Trainer(
        max_epochs=config.training.max_epochs,
        accelerator="auto",
        devices="auto",
        logger=False,
        callbacks=[checkpoint_callback],
    )

    # LitModel logs sample images with wandb.log() directly, so initialize
    # a disabled run to avoid requiring an external wandb session.
    wandb.init(mode="disabled", reinit=True)
    try:
        trainer.fit(model, datamodule=dm)
        predictions = trainer.predict(model=model, datamodule=dm, ckpt_path="best")
    finally:
        wandb.finish()

    test_output_dir = Path(config.data.data_path) / test_folder
    save_predictions(predictions, dm.test_dataset.prefixes, test_output_dir)

    # Evaluate using saved prediction figures (not raw model outputs).
    image_metrics = compare_folder(test_output_dir)
    if image_metrics is None:
        raise RuntimeError(
            f"No image-based test metrics produced for fold '{test_folder}' "
            f"under '{test_output_dir}'."
        )

    metrics = {
        "test_ssim": float(image_metrics["ssim_mean"]),
        "test_psnr": float(image_metrics["psnr_mean"]),
        "test_rmse": float(image_metrics["rmse_mean"]),
        # Use mean L1 over saved prediction images as a loss-like test score.
        "test_loss": float(image_metrics["l1_mean"]),
        "test_l1": float(image_metrics["l1_mean"]),
        "test_n_images": float(image_metrics["n_images"]),
    }
    metrics.update(
        {
            "test_folder": test_folder,
            "test_category": test_folder[0].lower(),
            "val_folders": "|".join(val_folders),
            "train_count": len(train_folders),
            "best_ckpt_path": checkpoint_callback.best_model_path,
            "best_val_score": float(checkpoint_callback.best_model_score)
            if checkpoint_callback.best_model_score is not None
            else None,
        }
    )

    # Remove any non-best checkpoint files that might still exist.
    best_ckpt = Path(checkpoint_callback.best_model_path) if checkpoint_callback.best_model_path else None
    for ckpt in fold_ckpt_dir.glob("*.ckpt"):
        if best_ckpt is None or ckpt.resolve() != best_ckpt.resolve():
            ckpt.unlink()

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Automatic leave-one-out cross-validation.")
    parser.add_argument("--config", default="loo_cv", help="Config name under configs/")
    parser.add_argument("--max-folds", type=int, default=None, help="Optional fold limit for smoke runs.")
    parser.add_argument(
        "--test-folders",
        type=str,
        default=None,
        help="Optional comma-separated test folders. If omitted, run all discovered folders.",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=None,
        help="Optional override for training.max_epochs (useful for quick validation).",
    )
    args = parser.parse_args()

    config = load_config("configs", env=args.config, to_class=False)
    if args.max_epochs is not None:
        config.training.max_epochs = args.max_epochs

    if "matmul_precision" in config.training:
        torch.set_float32_matmul_precision(str(config.training.matmul_precision))

    pl.seed_everything(int(config.training.seed), workers=True)

    data_path = Path(config.data.data_path)
    all_folders = discover_folders(data_path)
    if not all_folders:
        raise ValueError(f"No valid folders found under '{data_path}'.")

    categories = [str(c).lower() for c in config.cv.categories]
    grouped = group_by_category(all_folders, categories)
    for c in categories:
        if len(grouped[c]) < 2:
            raise ValueError(
                f"Category '{c}' must contain at least 2 folders for leave-one-out with validation."
            )

    if args.test_folders:
        requested = [x.strip() for x in args.test_folders.split(",") if x.strip()]
        test_folders = [x for x in all_folders if x in requested]
    else:
        test_folders = all_folders

    if args.max_folds is not None:
        test_folders = test_folders[: args.max_folds]

    fold_rows = []
    for idx, test_folder in enumerate(test_folders, start=1):
        print(f"\n=== Fold {idx}/{len(test_folders)} | Test: {test_folder} ===")
        val_folders = select_validation_folders(test_folder, grouped, categories)
        train_folders = [
            f for f in all_folders if f != test_folder and f not in set(val_folders)
        ]
        print(f"Validation folders: {val_folders}")
        print(f"Training folders: {len(train_folders)}")

        row = run_fold(config, test_folder, val_folders, train_folders)
        fold_rows.append(row)
        write_fold_csv(Path(config.cv.result_csv), fold_rows)

    summary_rows = compute_summary_rows(fold_rows, categories)
    write_summary_csv(Path(config.cv.summary_csv), summary_rows)
    print_summary(summary_rows)
    print(f"\nSaved fold results to: {config.cv.result_csv}")
    print(f"Saved summary to: {config.cv.summary_csv}")


if __name__ == "__main__":
    main()
