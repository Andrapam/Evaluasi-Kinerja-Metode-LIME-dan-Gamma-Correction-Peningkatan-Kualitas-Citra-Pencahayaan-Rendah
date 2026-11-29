"""
Gamma Correction + Evaluasi PSNR/SSIM
====================================
Modul untuk Andradhi Bondan (Kelas A, Kelompok 5).

Tugas:
  1. Baca pasangan citra low (gelap) dan high (ground truth) dari dataset LOL
     melalui dataset.load_pairs().
  2. Terapkan Gamma Correction:  s = c * (r / 255)^gamma
     dengan gamma < 1 untuk mencerahkan citra low-light.
  3. Hitung PSNR dan SSIM (dari metrics.py) antara hasil dan citra high.
  4. Simpan hasil ke results/gamma_results.csv dan cetak ringkasan.

Cara pakai:
  python src/gamma_correction.py
"""

import os
import csv
import numpy as np

# Modul fondasi bersama (dibuat oleh Salman & Argya)
from dataset import load_pairs, get_dataset_dir
from metrics import psnr, ssim

# ---------------------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------------------
GAMMAS = [0.3, 0.4, 0.5, 0.6, 0.7]  # variasi nilai gamma (< 1 = mencerahkan)
SPLIT = "eval15"                     # pakai 15 citra test (standar paper LIME)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(_SCRIPT_DIR)


# ---------------------------------------------------------------------------
# Metode Gamma Correction
# ---------------------------------------------------------------------------
def gamma_correct(img, gamma, c=255.0):
    """Terapkan gamma correction pada citra uint8.

    Rumus: s = c * (r/255)^gamma
      - gamma < 1 -> citra gelap menjadi lebih terang
      - gamma > 1 -> citra menjadi lebih gelap

    Parameter
    ---------
    img   : ndarray uint8, bentuk (H, W, 3)
    gamma : float, nilai gamma
    c     : float, konstanta penskalaan (default 255.0)

    Return
    ------
    ndarray uint8, citra hasil gamma correction.
    """
    img_norm = img.astype(np.float32) / 255.0
    out = c * np.power(img_norm, gamma)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Evaluasi
# ---------------------------------------------------------------------------
def evaluate_gamma(gammas=GAMMAS, split=SPLIT):
    """Loop semua pasangan citra, hitung PSNR & SSIM untuk tiap gamma.

    Return
    ------
    results : list[dict], satu dict per citra, key: file, psnr_g<g>, ssim_g<g>
    """
    pairs = load_pairs(split)

    results = []
    for p in pairs:
        row = {"file": p["name"]}
        for g in gammas:
            enhanced = gamma_correct(p["low"], g)
            row[f"psnr_g{g}"] = round(psnr(p["high"], enhanced), 4)
            row[f"ssim_g{g}"] = round(ssim(p["high"], enhanced), 4)
        results.append(row)

    # Baris rata-rata (mean) di paling bawah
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
    print("=" * 70)
    print("GAMMA CORRECTION + EVALUASI PSNR/SSIM")
    print("=" * 70)
    print(f"Dataset : {get_dataset_dir()}")
    print(f"Split   : {SPLIT}")
    print(f"Gamma   : {GAMMAS}")

    results = evaluate_gamma(GAMMAS, SPLIT)
    out_path = save_results(results, GAMMAS)

    print(f"\nHasil disimpan ke: {out_path}\n")
    print("-" * 70)
    header = f"{'file':<12}" + "".join(f"{'psnr_g' + str(g):>12}{'ssim_g' + str(g):>12}" for g in GAMMAS)
    print(header)
    print("-" * 70)
    for r in results:
        line = f"{r['file']:<12}"
        for g in GAMMAS:
            line += f"{r[f'psnr_g{g}']:>12}{r[f'ssim_g{g}']:>12}"
        print(line)
    print("-" * 70)

    # Ringkasan: gamma terbaik berdasarkan rata-rata PSNR & SSIM
    avg_row = results[-1]
    best_psnr = max(GAMMAS, key=lambda g: avg_row[f"psnr_g{g}"])
    best_ssim = max(GAMMAS, key=lambda g: avg_row[f"ssim_g{g}"])
    print("\nRINGKASAN:")
    print(f"  Gamma dengan PSNR rata-rata tertinggi : {best_psnr} "
          f"({avg_row[f'psnr_g{best_psnr}']} dB)")
    print(f"  Gamma dengan SSIM rata-rata tertinggi : {best_ssim} "
          f"({avg_row[f'ssim_g{best_ssim}']})")


if __name__ == "__main__":
    main()
