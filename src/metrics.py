"""
Fungsi metrik evaluasi kualitas citra: PSNR dan SSIM
====================================================
Modul untuk Salman Abdussalam (Kelas A, Kelompok 5).

Modul ini adalah SATU-SATUNYA sumber implementasi metrik yang dipakai
semua modul lain (gamma_correction.py, lime.py, experiment.py, visualize.py).

Kontrak fungsi:
    psnr(img1, img2) -> float (dB)
    ssim(img1, img2) -> float (0-1)

Ketentuan input:
    - img1, img2 : ndarray uint8, bentuk (H, W) grayscale ATAU (H, W, 3) RGB.
    - Ukuran kedua citra WAJIB sama.

Catatan:
    - PSNR:  nilai makin tinggi = makin mirip ground truth.  >30 dB bagus.
    - SSIM:  nilai 0..1, makin mendekati 1 = makin mirip ground truth.
"""

from skimage.metrics import peak_signal_noise_ratio as _psnr
from skimage.metrics import structural_similarity as _ssim


def psnr(img1, img2, data_range=255):
    """Hitung Peak Signal-to-Noise Ratio (PSNR) dalam dB.

    Parameter
    ---------
    img1, img2 : ndarray uint8 (H, W) atau (H, W, 3)
    data_range : int, rentang nilai piksel (default 255 untuk uint8)

    Return
    ------
    float, nilai PSNR (dB). Makin tinggi makin bagus.
    """
    return float(_psnr(img1, img2, data_range=data_range))


def ssim(img1, img2, data_range=255):
    """Hitung Structural Similarity Index Measure (SSIM).

    Mendukung citra grayscale (H, W) dan RGB (H, W, 3).

    Parameter
    ---------
    img1, img2 : ndarray uint8 (H, W) atau (H, W, 3)
    data_range : int, rentang nilai piksel (default 255 untuk uint8)

    Return
    ------
    float, nilai SSIM (0-1). Makin mendekati 1 makin bagus.
    """
    if img1.ndim == 3 and img1.shape[2] == 3:
        return float(_ssim(img1, img2, channel_axis=2, data_range=data_range))
    return float(_ssim(img1, img2, data_range=data_range))


# ---------------------------------------------------------------------------
# Uji cepat: jalankan dengan `python src/metrics.py`
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import numpy as np

    rng = np.random.default_rng(42)
    ref = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    identical = ref.copy()
    noisy = np.clip(ref.astype(np.int16) + rng.integers(-20, 20, size=ref.shape),
                   0, 255).astype(np.uint8)

    print("Uji metrik:")
    print(f"  PSNR (citra identik) : {psnr(ref, identical):.4f} dB  (harus sangat besar)")
    print(f"  PSNR (citra noisy)   : {psnr(ref, noisy):.4f} dB")
    print(f"  SSIM (citra identik) : {ssim(ref, identical):.4f}      (harus = 1.0)")
    print(f"  SSIM (citra noisy)   : {ssim(ref, noisy):.4f}")
