"""Plot perbandingan 4 kolom: Low -> Gamma -> LIME -> High."""

import os
import matplotlib.pyplot as plt

from dataset import load_pairs
from gamma_correction import gamma_correct
from metrics import psnr, ssim

try:
    from lime import enhance_lime
except ImportError:
    enhance_lime = None

SPLIT = "eval15"
GAMMA = 0.3
SAMPLE_NAMES = ["1.png", "179.png", "748.png", "23.png"]

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(_SCRIPT_DIR)


def select_pairs(pairs, sample_names=SAMPLE_NAMES, max_samples=4):
    """Pilih subset pasangan citra untuk plot."""
    if not pairs:
        raise ValueError("Daftar pasangan citra kosong.")

    if sample_names:
        by_name = {p["name"]: p for p in pairs}
        selected = [by_name[name] for name in sample_names if name in by_name]
        if selected:
            return selected[:max_samples]

    return pairs[:max_samples]


def plot_comparison(pairs, gamma=GAMMA, out_path=None, show=False):
    """Buat plot Low | Gamma | LIME | High lalu simpan ke PNG."""
    if out_path is None:
        out_path = os.path.join(PROJECT_DIR, "results", "comparison_plot.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    n_rows = len(pairs)
    fig, axes = plt.subplots(n_rows, 4, figsize=(16, 3.6 * n_rows), squeeze=False)

    for row_idx, pair in enumerate(pairs):
        name = pair["name"]
        low = pair["low"]
        high = pair["high"]
        gamma_img = gamma_correct(low, gamma)

        low_psnr, low_ssim = psnr(high, low), ssim(high, low)
        gam_psnr, gam_ssim = psnr(high, gamma_img), ssim(high, gamma_img)

        ax_low = axes[row_idx, 0]
        ax_low.imshow(low)
        ax_low.set_title(f"Low (Input)\nPSNR: {low_psnr:.2f} dB | SSIM: {low_ssim:.4f}",
                         fontsize=10, pad=6)
        ax_low.set_ylabel(name, fontsize=11, fontweight="bold", labelpad=8)
        ax_low.set_xticks([])
        ax_low.set_yticks([])

        ax_gam = axes[row_idx, 1]
        ax_gam.imshow(gamma_img)
        ax_gam.set_title(f"Gamma (γ={gamma})\nPSNR: {gam_psnr:.2f} dB | SSIM: {gam_ssim:.4f}",
                         fontsize=10, pad=6)
        ax_gam.axis("off")

        ax_lime = axes[row_idx, 2]
        if enhance_lime is not None:
            lime_img = enhance_lime(low)
            lime_psnr, lime_ssim = psnr(high, lime_img), ssim(high, lime_img)
            ax_lime.imshow(lime_img)
            ax_lime.set_title(f"LIME\nPSNR: {lime_psnr:.2f} dB | SSIM: {lime_ssim:.4f}",
                              fontsize=10, pad=6)
            ax_lime.axis("off")
        else:
            ax_lime.set_facecolor("#f0f0f0")
            ax_lime.text(0.5, 0.5, "LIME\n(menunggu src/lime.py)",
                         ha="center", va="center", fontsize=10, color="#555555",
                         transform=ax_lime.transAxes)
            ax_lime.set_xticks([])
            ax_lime.set_yticks([])

        ax_high = axes[row_idx, 3]
        ax_high.imshow(high)
        ax_high.set_title("High (Ground Truth)\nReferensi", fontsize=10, pad=6)
        ax_high.axis("off")

    fig.suptitle("Perbandingan Peningkatan Kualitas Citra Low-Light (Low → Gamma → LIME → High)",
                 fontsize=13, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")

    if show:
        plt.show()
    plt.close(fig)

    return out_path


def main():
    print("=" * 60)
    print("VISUALISASI PERBANDINGAN: LOW -> GAMMA -> LIME -> HIGH")
    print("=" * 60)

    pairs = load_pairs(SPLIT)
    selected = select_pairs(pairs, SAMPLE_NAMES, max_samples=4)
    print(f"Sampel dipilih ({len(selected)} citra): {[p['name'] for p in selected]}")

    out_path = plot_comparison(selected, gamma=GAMMA, show=False)
    print(f"Plot perbandingan disimpan ke: {out_path}")


if __name__ == "__main__":
    main()
