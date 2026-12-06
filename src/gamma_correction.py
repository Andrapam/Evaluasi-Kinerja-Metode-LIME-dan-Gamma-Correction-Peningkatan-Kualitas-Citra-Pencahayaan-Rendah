"""Gamma Correction: s = c * (r/255)^gamma + evaluasi PSNR/SSIM."""

import os
import csv
import numpy as np

from dataset import load_pairs, get_dataset_dir
from metrics import psnr, ssim

GAMMAS = [0.3, 0.4, 0.5, 0.6, 0.7]
SPLIT = "eval15"

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(_SCRIPT_DIR)


def gamma_correct(img, gamma, c=255.0):
    """Terapkan gamma correction pada citra uint8. gamma < 1 -> lebih terang."""
    img_norm = img.astype(np.float32) / 255.0
    out = c * np.power(img_norm, gamma)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def evaluate_gamma(gammas=GAMMAS, split=SPLIT):
    """Hitung PSNR & SSIM untuk tiap gamma pada semua pasangan citra."""
    pairs = load_pairs(split)

    results = []
    for p in pairs:
        row = {"file": p["name"]}
        for g in gammas:
            enhanced = gamma_correct(p["low"], g)
            row[f"psnr_g{g}"] = round(psnr(p["high"], enhanced), 4)
            row[f"ssim_g{g}"] = round(ssim(p["high"], enhanced), 4)
        results.append(row)

    avg = {"file": "RATA-RATA"}
    for g in gammas:
        avg[f"psnr_g{g}"] = round(float(np.mean([r[f"psnr_g{g}"] for r in results])), 4)
        avg[f"ssim_g{g}"] = round(float(np.mean([r[f"ssim_g{g}"] for r in results])), 4)
    results.append(avg)

    return results


def save_results(results, gammas=GAMMAS, out_path=None):
    """Simpan hasil ke CSV di folder results/."""
    if out_path is None:
        out_path = os.path.join(PROJECT_DIR, "results", "gamma_results.csv")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    fieldnames = ["file"] + [f"{m}_g{g}" for g in gammas for m in ["psnr", "ssim"]]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    return out_path


def main():
    print("=" * 60)
    print("GAMMA CORRECTION + EVALUASI PSNR/SSIM")
    print("=" * 60)
    print(f"Dataset : {get_dataset_dir()}")
    print(f"Split   : {SPLIT}")
    print(f"Gamma   : {GAMMAS}")

    results = evaluate_gamma(GAMMAS, SPLIT)
    out_path = save_results(results, GAMMAS)
    print(f"\nHasil disimpan ke: {out_path}\n")

    avg_row = results[-1]
    best_psnr = max(GAMMAS, key=lambda g: avg_row[f"psnr_g{g}"])
    best_ssim = max(GAMMAS, key=lambda g: avg_row[f"ssim_g{g}"])
    print("RINGKASAN:")
    print(f"  Gamma PSNR tertinggi : {best_psnr} ({avg_row[f'psnr_g{best_psnr}']} dB)")
    print(f"  Gamma SSIM tertinggi : {best_ssim} ({avg_row[f'ssim_g{best_ssim}']})")


if __name__ == "__main__":
    main()
