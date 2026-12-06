"""Proses satu gambar: Gamma + LIME, simpan plot + cetak PSNR/SSIM."""

import os
import sys

# Izinkan import modul dari folder src/ tanpa mengubah file aslinya.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import load_pairs
from gamma_correction import gamma_correct
from lime import enhance_lime
from metrics import psnr, ssim

GAMMA = 0.3
SPLIT = "eval15"


def proses_satu(nama_gambar, split=SPLIT, gamma=GAMMA, folder_output=None):
    """Proses 1 gambar: kembalikan (out_path, info_dict)."""
    if folder_output is None:
        folder_output = os.path.join(PROJECT_DIR, "results", "pilihan")
    os.makedirs(folder_output, exist_ok=True)

    pasangan = {p["name"]: p for p in load_pairs(split)}
    if nama_gambar not in pasangan:
        raise KeyError(f"Gambar '{nama_gambar}' tidak ada di split '{split}'")

    pair = pasangan[nama_gambar]
    low, high = pair["low"], pair["high"]

    gamma_img = gamma_correct(low, gamma)
    lime_img = enhance_lime(low)

    info = {
        "nama": nama_gambar,
        "gamma_psnr": psnr(high, gamma_img),
        "gamma_ssim": ssim(high, gamma_img),
        "lime_psnr": psnr(high, lime_img),
        "lime_ssim": ssim(high, lime_img),
    }

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    axes[0].imshow(low)
    axes[0].set_title("Low (Input)", fontsize=10)
    axes[1].imshow(gamma_img)
    axes[1].set_title(f"Gamma (γ={gamma})\nPSNR: {info['gamma_psnr']:.2f} dB | "
                      f"SSIM: {info['gamma_ssim']:.4f}", fontsize=10)
    axes[2].imshow(lime_img)
    axes[2].set_title(f"LIME\nPSNR: {info['lime_psnr']:.2f} dB | "
                      f"SSIM: {info['lime_ssim']:.4f}", fontsize=10)
    axes[3].imshow(high)
    axes[3].set_title("High (Ground Truth)", fontsize=10)

    fig.suptitle(f"Perbandingan - {nama_gambar}", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    out_path = os.path.join(folder_output, nama_gambar)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return out_path, info


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Pemakaian: python tools/proses_satu.py <nama_gambar>")

    nama = sys.argv[1]
    out_path, info = proses_satu(nama)

    print(f"Gambar : {nama}")
    print(f"Gamma  : PSNR {info['gamma_psnr']:.4f} dB | SSIM {info['gamma_ssim']:.4f}")
    print(f"LIME   : PSNR {info['lime_psnr']:.4f} dB | SSIM {info['lime_ssim']:.4f}")
    print(f"Output : {out_path}")
