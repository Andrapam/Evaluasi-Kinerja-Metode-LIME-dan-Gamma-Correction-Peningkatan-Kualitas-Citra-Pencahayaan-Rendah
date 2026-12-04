
import os
import csv
import numpy as np

from dataset import load_pairs
from metrics import psnr, ssim


# Parameter eksperimen LIME
SPLIT = "eval15"
ALPHA = 0.15
EPSILON = 1e-3
ITERATIONS = 100
TOLERANCE = 1e-5
GAMMA_ILLUMINATION = 0.8
MIN_ILLUMINATION = 0.05

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(_SCRIPT_DIR)


# Mengestimasi iluminasi awal berdasarkan nilai maksimum RGB
def estimate_initial_illumination(img):
    if not isinstance(img, np.ndarray):
        raise TypeError("img harus berupa numpy.ndarray")

    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("img harus berupa citra RGB (H, W, 3)")

    img_norm = img.astype(np.float32) / 255.0
    return np.max(img_norm, axis=2)


# Menghitung sistem persamaan berdasarkan bobot gradien horizontal dan vertikal
def _apply_weighted_system(x, weight_x, weight_y, alpha):
    result = x.copy()

    if x.shape[1] > 1:
        diff_x = x[:, 1:] - x[:, :-1]
        flux_x = weight_x * diff_x
        result[:, :-1] -= alpha * flux_x
        result[:, 1:] += alpha * flux_x

    if x.shape[0] > 1:
        diff_y = x[1:, :] - x[:-1, :]
        flux_y = weight_y * diff_y
        result[:-1, :] -= alpha * flux_y
        result[1:, :] += alpha * flux_y

    return result


# Memperhalus peta iluminasi menggunakan Preconditioned Conjugate Gradient (PCG)
def refine_illumination_map(
    illumination,
    alpha=ALPHA,
    epsilon=EPSILON,
    iterations=ITERATIONS,
    tolerance=TOLERANCE
):
    t0 = np.asarray(illumination, dtype=np.float32)

    if t0.ndim != 2 or t0.size == 0:
        raise ValueError("illumination harus berupa array 2D")

    if alpha < 0 or epsilon <= 0 or iterations < 0 or tolerance <= 0:
        raise ValueError("Parameter tidak valid")

    # Menghitung gradien horizontal dan vertikal
    grad_x = np.abs(t0[:, 1:] - t0[:, :-1])
    grad_y = np.abs(t0[1:, :] - t0[:-1, :])

    # Menghitung bobot berdasarkan perubahan intensitas piksel
    weight_x = 1.0 / (grad_x + epsilon)
    weight_y = 1.0 / (grad_y + epsilon)

    # Membentuk diagonal matriks untuk preconditioning
    diagonal = np.ones_like(t0, dtype=np.float32)

    if t0.shape[1] > 1:
        diagonal[:, :-1] += alpha * weight_x
        diagonal[:, 1:] += alpha * weight_x

    if t0.shape[0] > 1:
        diagonal[:-1, :] += alpha * weight_y
        diagonal[1:, :] += alpha * weight_y

    def apply_a(value):
        return _apply_weighted_system(
            value, weight_x, weight_y, alpha
        )

    # Inisialisasi solusi dan residual PCG
    solution = t0.copy()
    residual = t0 - apply_a(solution)
    z = residual / diagonal
    direction = z.copy()

    rz_old = float(np.sum(residual * z))
    norm_b = float(np.linalg.norm(t0)) + epsilon

    # Iterasi PCG sampai konvergen atau mencapai batas iterasi
    for _ in range(int(iterations)):
        a_direction = apply_a(direction)
        denominator = float(np.sum(direction * a_direction))

        if denominator <= 0:
            break

        step = rz_old / denominator

        solution += step * direction
        residual -= step * a_direction

        if float(np.linalg.norm(residual)) <= tolerance * norm_b:
            break

        z = residual / diagonal
        rz_new = float(np.sum(residual * z))

        if rz_old <= 0:
            break

        direction = z + (rz_new / rz_old) * direction
        rz_old = rz_new

    return np.clip(solution, 0.0, 1.0).astype(np.float32)


# Fungsi utama untuk meningkatkan kualitas citra menggunakan LIME
def enhance_lime(
    img,
    alpha=ALPHA,
    epsilon=EPSILON,
    iterations=ITERATIONS,
    tolerance=TOLERANCE,
    gamma_illumination=GAMMA_ILLUMINATION,
    min_illumination=MIN_ILLUMINATION
):
    if not isinstance(img, np.ndarray):
        raise TypeError("img harus berupa numpy.ndarray")

    if img.dtype != np.uint8:
        raise TypeError("img harus bertipe uint8")

    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("img harus berupa citra RGB (H, W, 3)")

    if not 0 < min_illumination <= 1:
        raise ValueError("min_illumination harus berada pada rentang (0, 1]")

    if gamma_illumination <= 0:
        raise ValueError("gamma_illumination harus lebih besar dari 0")

    img_norm = img.astype(np.float32) / 255.0

    # Estimasi dan penyempurnaan peta iluminasi
    initial_map = estimate_initial_illumination(img)

    refined_map = refine_illumination_map(
        initial_map,
        alpha=alpha,
        epsilon=epsilon,
        iterations=iterations,
        tolerance=tolerance
    )

    # Penyesuaian gamma pada peta iluminasi
    adjusted_map = np.power(
        refined_map,
        gamma_illumination
    )

    safe_map = np.maximum(
        adjusted_map,
        min_illumination
    )

    # Membagi citra dengan peta iluminasi untuk meningkatkan kecerahan
    enhanced = img_norm / safe_map[..., np.newaxis]

    enhanced = np.clip(enhanced, 0.0, 1.0)

    return (enhanced * 255.0).round().astype(np.uint8)


# Mengevaluasi hasil LIME menggunakan PSNR dan SSIM
def evaluate_lime(
    split=SPLIT,
    alpha=ALPHA,
    epsilon=EPSILON,
    iterations=ITERATIONS,
    tolerance=TOLERANCE,
    gamma_illumination=GAMMA_ILLUMINATION,
    min_illumination=MIN_ILLUMINATION
):
    pairs = load_pairs(split)

    if not pairs:
        raise RuntimeError(
            f"Tidak ada pasangan citra pada split '{split}'"
        )

    results = []

    for pair in pairs:
        enhanced = enhance_lime(
            pair["low"],
            alpha=alpha,
            epsilon=epsilon,
            iterations=iterations,
            tolerance=tolerance,
            gamma_illumination=gamma_illumination,
            min_illumination=min_illumination
        )

        results.append({
            "file": pair["name"],
            "psnr_lime": round(
                psnr(pair["high"], enhanced), 4
            ),
            "ssim_lime": round(
                ssim(pair["high"], enhanced), 4
            )
        })

    # Menghitung rata-rata hasil evaluasi seluruh citra
    results.append({
        "file": "RATA-RATA",
        "psnr_lime": round(
            float(np.mean([
                row["psnr_lime"] for row in results
            ])), 4
        ),
        "ssim_lime": round(
            float(np.mean([
                row["ssim_lime"] for row in results
            ])), 4
        )
    })

    return results


# Menyimpan hasil evaluasi ke dalam file CSV
def save_results(results, out_path=None):
    if out_path is None:
        out_path = os.path.join(
            PROJECT_DIR,
            "results",
            "lime_results.csv"
        )

    output_dir = os.path.dirname(out_path)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    fieldnames = [
        "file",
        "psnr_lime",
        "ssim_lime"
    ]

    with open(
        out_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )
        writer.writeheader()
        writer.writerows(results)

    return out_path


# Menjalankan seluruh proses evaluasi LIME
def main():
    print("=" * 60)
    print("LIME - IMAGE ENHANCEMENT")
    print("=" * 60)

    print(f"Dataset split       : {SPLIT}")
    print(f"Alpha               : {ALPHA}")
    print(f"Epsilon             : {EPSILON}")
    print(f"Iterations          : {ITERATIONS}")
    print(f"Gamma illumination  : {GAMMA_ILLUMINATION}")

    results = evaluate_lime()
    out_path = save_results(results)

    print(f"\nHasil disimpan ke: {out_path}")

    print("\nHASIL EVALUASI")
    print("-" * 45)
    print(f"{'File':<18}{'PSNR (dB)':>14}{'SSIM':>12}")
    print("-" * 45)

    for row in results:
        print(
            f"{row['file']:<18}"
            f"{row['psnr_lime']:>14.4f}"
            f"{row['ssim_lime']:>12.4f}"
        )

    print("-" * 45)


if __name__ == "__main__":
    main()
