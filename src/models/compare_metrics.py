import argparse
import csv
import os
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim


def load_complex_image(real_image_path, imag_image_path):
    real_image = cv2.imread(real_image_path, cv2.IMREAD_GRAYSCALE) / 255.0
    imag_image = cv2.imread(imag_image_path, cv2.IMREAD_GRAYSCALE) / 255.0
    if real_image is None or imag_image is None:
        return None
    return cv2.merge((real_image, imag_image))


def compare_images(predicted_image, gt_image):
    ssim_value = ssim(predicted_image, gt_image, channel_axis=-1, data_range=1.0)
    psnr_value = cv2.PSNR(predicted_image, gt_image)
    mae_value = float(cv2.norm(predicted_image.astype(np.float64) - gt_image.astype(np.float64), cv2.NORM_L1))
    rmse_value = float(cv2.norm(predicted_image.astype(np.float64) - gt_image.astype(np.float64), cv2.NORM_L2))
    n_pixels = predicted_image.size
    rmse_value = rmse_value / np.sqrt(n_pixels)
    mae_value = mae_value / n_pixels
    return ssim_value, psnr_value, mae_value, rmse_value


def compare_folder(folder_path):
    """Compare Predicted_Real/Imaginary against GT_Real/Imaginary for one object folder."""
    folder_path = Path(folder_path)
    pred_real_dir = folder_path / "Predicted_Real"
    pred_imag_dir = folder_path / "Predicted_Imaginary"
    gt_real_dir = folder_path / "GT_Real"
    gt_imag_dir = folder_path / "GT_Imaginary"

    for d in [pred_real_dir, pred_imag_dir, gt_real_dir, gt_imag_dir]:
        if not d.is_dir():
            print(f"  Skipping {folder_path.name}: missing {d.name}")
            return None

    pred_files = sorted(f.stem for f in pred_real_dir.glob("*.png"))
    if not pred_files:
        print(f"  Skipping {folder_path.name}: no predicted images")
        return None

    ssim_vals, psnr_vals, mae_vals, rmse_vals = [], [], [], []

    for prefix in pred_files:
        gt_real_path = str(gt_real_dir / f"{prefix}.png")
        gt_imag_path = str(gt_imag_dir / f"{prefix}.png")
        pred_real_path = str(pred_real_dir / f"{prefix}.png")
        pred_imag_path = str(pred_imag_dir / f"{prefix}.png")

        gt_img = load_complex_image(gt_real_path, gt_imag_path)
        pred_img = load_complex_image(pred_real_path, pred_imag_path)
        if gt_img is None or pred_img is None:
            continue

        if gt_img.shape != pred_img.shape:
            pred_img = cv2.resize(pred_img, (gt_img.shape[1], gt_img.shape[0]),
                                  interpolation=cv2.INTER_AREA)

        s, p, l, r = compare_images(pred_img, gt_img)
        ssim_vals.append(s)
        psnr_vals.append(p)
        mae_vals.append(l)
        rmse_vals.append(r)

    if not ssim_vals:
        return None

    return {
        "folder": folder_path.name,
        "n_images": len(ssim_vals),
        "ssim_mean": np.mean(ssim_vals),
        "ssim_std": np.std(ssim_vals),
        "psnr_mean": np.mean(psnr_vals),
        "psnr_std": np.std(psnr_vals),
        "mae_mean": np.mean(mae_vals),
        "mae_std": np.std(mae_vals),
        "rmse_mean": np.mean(rmse_vals),
        "rmse_std": np.std(rmse_vals),
    }


def print_row(row):
    print(
        f"  {row['folder']:>8} | "
        f"SSIM {row['ssim_mean']:.4f}±{row['ssim_std']:.4f} | "
        f"PSNR {row['psnr_mean']:.2f}±{row['psnr_std']:.2f} | "
        f"MAE {row['mae_mean']:.4f}±{row['mae_std']:.4f} | "
        f"RMSE {row['rmse_mean']:.4f}±{row['rmse_std']:.4f} | "
        f"n={row['n_images']}"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Compare Predicted vs GT images in dataset folders."
    )
    parser.add_argument(
        "path",
        type=str,
        help="Path to a single object folder or a parent directory containing multiple object folders.",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Optional path to save per-folder metrics as CSV.",
    )
    args = parser.parse_args()

    root = Path(args.path)

    if (root / "Predicted_Real").is_dir():
        folders = [root]
    else:
        folders = sorted(
            d for d in root.iterdir()
            if d.is_dir() and (d / "Predicted_Real").is_dir()
        )

    if not folders:
        print(f"No folders with Predicted_Real found under {root}")
        return

    rows = []
    for folder in folders:
        result = compare_folder(folder)
        if result is not None:
            rows.append(result)
            print_row(result)

    if not rows:
        print("No valid comparisons found.")
        return

    all_ssim = [r["ssim_mean"] for r in rows]
    all_psnr = [r["psnr_mean"] for r in rows]
    all_mae = [r["mae_mean"] for r in rows]
    all_rmse = [r["rmse_mean"] for r in rows]
    print(
        f"\n  {'Overall':>8} | "
        f"SSIM {np.mean(all_ssim):.4f}±{np.std(all_ssim):.4f} | "
        f"PSNR {np.mean(all_psnr):.2f}±{np.std(all_psnr):.2f} | "
        f"MAE {np.mean(all_mae):.4f}±{np.std(all_mae):.4f} | "
        f"RMSE {np.mean(all_rmse):.4f}±{np.std(all_rmse):.4f} | "
        f"n={len(rows)} folders"
    )

    if args.csv:
        csv_path = Path(args.csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(rows[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved metrics CSV to {csv_path}")


if __name__ == "__main__":
    main()
