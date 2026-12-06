"""Metrik evaluasi PSNR dan SSIM (murni numpy)."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def psnr(img1, img2, data_range=255):
    """PSNR = 10 * log10(MAX^2 / MSE), satuan dB."""
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10((data_range ** 2) / mse))


def _box_mean(img, size=7):
    """Rata-rata lokal jendela persegi (border reflect) via sliding_window_view."""
    k = size // 2
    padded = np.pad(img.astype(np.float64), k, mode="reflect")
    windows = sliding_window_view(padded, (size, size))
    return windows.mean(axis=(-2, -1))


def _ssim_gray(x, y, L, win_size):
    """SSIM satu kanal dengan jendela lokal win_size x win_size."""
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

    n = win_size ** 2
    var_x = (mu_xx - mu_x ** 2) * n / (n - 1)
    var_y = (mu_yy - mu_y ** 2) * n / (n - 1)
    cov_xy = (mu_xy - mu_x * mu_y) * n / (n - 1)

    num = (2 * mu_x * mu_y + C1) * (2 * cov_xy + C2)
    den = (mu_x ** 2 + mu_y ** 2 + C1) * (var_x + var_y + C2)
    return float(np.mean(num / den))


def ssim(img1, img2, data_range=255, win_size=7):
    """SSIM (0-1). RGB dihitung per kanal lalu dirata-rata."""
    L = data_range
    if img1.ndim == 3 and img1.shape[2] == 3:
        scores = [_ssim_gray(img1[..., c], img2[..., c], L, win_size)
                  for c in range(img1.shape[2])]
        return float(np.mean(scores))
    return _ssim_gray(img1, img2, L, win_size)


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    ref = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    identical = ref.copy()
    noisy = np.clip(ref.astype(np.int16) + rng.integers(-20, 20, size=ref.shape),
                    0, 255).astype(np.uint8)

    print("Uji metrik (pure numpy):")
    print(f"  PSNR identik : {psnr(ref, identical):.4f} dB")
    print(f"  PSNR noisy   : {psnr(ref, noisy):.4f} dB")
    print(f"  SSIM identik : {ssim(ref, identical):.4f}")
    print(f"  SSIM noisy   : {ssim(ref, noisy):.4f}")
