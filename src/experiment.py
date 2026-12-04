"""
Experiment: gabungkan hasil Gamma Correction dan LIME jadi satu tabel
=====================================================================
Modul untuk Salman Abdussalam (Kelas A, Kelompok 5).

Yang dilakukan:
  1. Hitung BASELINE: PSNR dan SSIM citra low (tanpa enhancement)
     terhadap citra ground truth (high), rata-rata seluruh citra eval15.
  2. Baca results/gamma_results.csv -> ambil baris RATA-RATA.
     Gamma yang dipakai = gamma dengan PSNR rata-rata tertinggi.
  3. Baca results/lime_results.csv  -> ambil baris RATA-RATA.
  4. Cetak tabel: Baseline vs Gamma vs LIME, simpan ke results/summary.csv.

Urutan menjalankan (semua dari folder proyek):
  python src/gamma_correction.py   -> membuat results/gamma_results.csv
  python src/lime.py               -> membuat results/lime_results.csv
  python src/experiment.py         -> membuat results/summary.csv

CATATAN: ketiga angka harus dihitung dengan versi metrics.py yang SAMA.
Kalau metrics.py diganti, jalankan ulang gamma_correction.py dan lime.py.
"""

import os
import csv
import numpy as np

from dataset import load_pairs
from metrics import psnr, ssim

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(_SCRIPT_DIR)
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
SPLIT = "eval15"


def hitung_baseline(split=SPLIT):
    """Rata-rata PSNR dan SSIM citra low vs ground truth (tanpa enhancement)."""
    psnr_list, ssim_list = [], []
    for pair in load_pairs(split):
        psnr_list.append(psnr(pair["high"], pair["low"]))
        ssim_list.append(ssim(pair["high"], pair["low"]))
    return float(np.mean(psnr_list)), float(np.mean(ssim_list))


def baca_rata_rata(nama_file):
    """Ambil baris 'RATA-RATA' dari sebuah CSV di folder results."""
    path = os.path.join(RESULTS_DIR, nama_file)
    if not os.path.exists(path):
        raise SystemExit(f"File {path} belum ada. Jalankan dulu skrip penghasilnya.")
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["file"] == "RATA-RATA":
                return row
    raise SystemExit(f"Baris RATA-RATA tidak ditemukan di {path}")


def main():
    # 1) Baseline
    base_psnr, base_ssim = hitung_baseline()

    # 2) Gamma: pilih gamma dengan PSNR rata-rata tertinggi
    gamma_row = baca_rata_rata("gamma_results.csv")
    daftar_gamma = [k.split("_g")[1] for k in gamma_row if k.startswith("psnr_g")]
    gamma_terbaik = max(daftar_gamma, key=lambda g: float(gamma_row[f"psnr_g{g}"]))
    gamma_psnr = float(gamma_row[f"psnr_g{gamma_terbaik}"])
    gamma_ssim = float(gamma_row[f"ssim_g{gamma_terbaik}"])

    # 3) LIME
    lime_row = baca_rata_rata("lime_results.csv")
    lime_psnr = float(lime_row["psnr_lime"])
    lime_ssim = float(lime_row["ssim_lime"])

    # 4) Tabel ringkasan
    ringkasan = [
        {"metode": "Baseline", "psnr": round(base_psnr, 4), "ssim": round(base_ssim, 4)},
        {"metode": f"Gamma (gamma={gamma_terbaik})", "psnr": gamma_psnr, "ssim": gamma_ssim},
        {"metode": "LIME", "psnr": lime_psnr, "ssim": lime_ssim},
    ]

    print("=" * 50)
    print("RINGKASAN PERBANDINGAN (rata-rata eval15)")
    print("=" * 50)
    print(f"{'Metode':<22}{'PSNR (dB)':>12}{'SSIM':>10}")
    print("-" * 44)
    for r in ringkasan:
        print(f"{r['metode']:<22}{r['psnr']:>12.4f}{r['ssim']:>10.4f}")
    print("-" * 44)
    print("Gamma yang ditampilkan = gamma dengan PSNR rata-rata tertinggi.")
    print("Hasil semua gamma ada di results/gamma_results.csv.")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, "summary.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metode", "psnr", "ssim"])
        writer.writeheader()
        writer.writerows(ringkasan)
    print(f"\nRingkasan disimpan ke: {out}")


if __name__ == "__main__":
    main()
