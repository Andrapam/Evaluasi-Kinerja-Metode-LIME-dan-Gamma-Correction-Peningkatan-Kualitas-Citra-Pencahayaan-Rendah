"""
Fungsi metrik evaluasi kualitas citra: PSNR dan SSIM
====================================================
Modul untuk Salman Abdussalam (Kelas A, Kelompok 5).

PENTING: implementasi MURNI (pure numpy) tanpa library pengolah citra
(OpenCV / scikit-image). Sesuai aturan final project: metode yang berkaitan
dengan materi wajib diimplementasikan sendiri dari rumusnya.

Kontrak fungsi:
    psnr(img1, img2) -> float (dB)
    ssim(img1, img2) -> float (0-1)

Ketentuan input:
    - img1, img2 : ndarray uint8, bentuk (H, W) grayscale ATAU (H, W, 3) RGB.
    - Ukuran kedua citra WAJIB sama.

Rumus yang diimplementasikan:
    PSNR = 10 * log10( MAX^2 / MSE ),  MSE = mean((img1 - img2)^2)
    SSIM = ((2*mu_x*mu_y + C1)(2*sigma_xy + C2))
           / ((mu_x^2 + mu_y^2 + C1)(sigma_x^2 + sigma_y^2 + C2))
    dengan C1 = (0.01*L)^2, C2 = (0.03*L)^2, L = data_range,
    mu dan sigma dihitung pada jendela lokal 7x7 (border reflect).
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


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
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10((data_range ** 2) / mse))


def _box_mean(img, size=7):
    """Rata-rata lokal dengan jendela persegi `size x size` (border reflect).

    Implementasi pure numpy memakai sliding_window_view (tanpa scipy/cv2).
    """
    k = size // 2
    padded = np.pad(img.astype(np.float64), k, mode="reflect")
    windows = sliding_window_view(padded, (size, size))
    return windows.mean(axis=(-2, -1))


def _ssim_gray(x, y, L, win_size):
    """SSIM untuk satu kanal (grayscale), rumus standar jendela lokal."""
    K1, K2 = 0.01, 0.03
    C1 = (K1 * L) ** 2
    C2 = (K2 * L) ** 2

    x = x.astype(np.float64)
    y = y.astype(np.float64)

    mu_x = _box_mean(x, win_size)
    mu_y = _box_mean(y, win_size)
    mu_xx = _box_mean(x * x, win_size)
    mu_yy = _box_mean(y * y, win_size)
    mu_xy = _box_mean(x * y, win_size)

    # Koreksi sample covariance: bagi dengan (N - 1) sesuai definisi standar.
    n = win_size ** 2
    var_x = (mu_xx - mu_x ** 2) * n / (n - 1)
    var_y = (mu_yy - mu_y ** 2) * n / (n - 1)
    cov_xy = (mu_xy - mu_x * mu_y) * n / (n - 1)

    num = (2 * mu_x * mu_y + C1) * (2 * cov_xy + C2)
    den = (mu_x ** 2 + mu_y ** 2 + C1) * (var_x + var_y + C2)
    return float(np.mean(num / den))


def ssim(img1, img2, data_range=255, win_size=7):
    """Hitung Structural Similarity Index Measure (SSIM).

    Mendukung citra grayscale (H, W) dan RGB (H, W, 3). Untuk RGB, SSIM
    dihitung per kanal lalu dirata-rata.

    Parameter
    ---------
    img1, img2 : ndarray uint8 (H, W) atau (H, W, 3)
    data_range : int, rentang nilai piksel (default 255 untuk uint8)
    win_size   : int, ukuran jendela lokal (default 7)

    Return
    ------
    float, nilai SSIM (0-1). Makin mendekati 1 makin bagus.
    """
    L = data_range
    if img1.ndim == 3 and img1.shape[2] == 3:
        scores = [_ssim_gray(img1[..., c], img2[..., c], L, win_size)
                  for c in range(img1.shape[2])]
        return float(np.mean(scores))
    return _ssim_gray(img1, img2, L, win_size)


# ---------------------------------------------------------------------------
# Uji cepat: jalankan dengan `python src/metrics.py`
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(42)
    ref = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    identical = ref.copy()
    noisy = np.clip(ref.astype(np.int16) + rng.integers(-20, 20, size=ref.shape),
                   0, 255).astype(np.uint8)

    print("Uji metrik (pure numpy):")
    print(f"  PSNR (citra identik) : {psnr(ref, identical):.4f} dB  (harus sangat besar)")
    print(f"  PSNR (citra noisy)   : {psnr(ref, noisy):.4f} dB")
    print(f"  SSIM (citra identik) : {ssim(ref, identical):.4f}      (harus = 1.0)")
    print(f"  SSIM (citra noisy)   : {ssim(ref, noisy):.4f}")
