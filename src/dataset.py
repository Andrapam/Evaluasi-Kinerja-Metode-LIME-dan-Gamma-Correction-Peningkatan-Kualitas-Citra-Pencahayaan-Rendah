"""
Loader dataset LOL (LOw-Light) + validasi pasangan low-high
===========================================================
Modul untuk Argya Seno (Kelas A, Kelompok 5).

Modul ini menyediakan cara BAKU untuk membaca dataset LOL sehingga semua
modul lain (gamma_correction.py, lime.py, experiment.py, visualize.py)
menggunakan logika load yang sama.

Kontrak fungsi:
    get_dataset_dir() -> str
    list_image_names(split="eval15") -> list[str]
    load_pairs(split="eval15") -> list[dict]

Setiap elemen hasil load_pairs berbentuk:
    {
        "name": str,                # nama file, mis. "1.png"
        "low":  ndarray uint8 RGB,  # citra gelap
        "high": ndarray uint8 RGB,  # citra ground truth
    }
"""

import os
import glob
import cv2

# Lokasi dataset dicari otomatis naik 2 level dari file ini:
#   src/dataset.py -> PCD-LIME-GammaCorrection/ -> (parent) .../archive/lol_dataset
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(_SCRIPT_DIR)
PARENT_DIR = os.path.dirname(PROJECT_DIR)


def get_dataset_dir():
    """Kembalikan path root dataset LOL.

    Prioritas:
      1. Environment variable LOL_DATASET (jika di-set).
      2. Lokasi default: ../archive/lol_dataset (relatif terhadap folder proyek).
      3. Lokasi proyek: dataset/lol_dataset di dalam folder proyek (jika ada).
      4. Lokasi fallback: dataset/ di dalam folder proyek (struktur repo).
    """
    if os.environ.get("LOL_DATASET"):
        return os.environ["LOL_DATASET"]

    default = os.path.join(PARENT_DIR, "archive", "lol_dataset")
    if os.path.isdir(default):
        return default

    nested = os.path.join(PROJECT_DIR, "dataset", "lol_dataset")
    if os.path.isdir(nested):
        return nested

    return os.path.join(PROJECT_DIR, "dataset")


def list_image_names(split="eval15"):
    """Kembalikan daftar nama file citra pada split tertentu (low == high)."""
    ds = get_dataset_dir()
    low_dir = os.path.join(ds, split, "low")
    high_dir = os.path.join(ds, split, "high")

    low_files = sorted(os.path.basename(p) for p in glob.glob(os.path.join(low_dir, "*.png")))
    high_files = sorted(os.path.basename(p) for p in glob.glob(os.path.join(high_dir, "*.png")))

    if low_files != high_files:
        raise ValueError(
            f"Nama file low dan high pada split '{split}' tidak cocok 1:1!\n"
            f"  low  : {len(low_files)} file\n"
            f"  high : {len(high_files)} file\n"
            f"  Path : {ds}"
        )
    return low_files


def _read_rgb(path):
    """Baca citra dan konversi BGR (OpenCV) -> RGB.

    Catatan: cv2.imread hanya dipakai untuk I/O (membaca file), bukan untuk
    metode pengolahan citra. Konversi kanal BGR->RGB dilakukan murni numpy.
    """
    img = cv2.imread(path)
    if img is None:
        raise IOError(f"Gagal membaca citra: {path}")
    return img[:, :, ::-1].copy()  # BGR -> RGB, murni numpy


def load_pairs(split="eval15"):
    """Muat SEMUA pasangan citra low-high pada split tertentu.

    Return
    ------
    list[dict], tiap elemen berisi name, low, high (ndarray uint8 RGB).
    """
    ds = get_dataset_dir()
    names = list_image_names(split)

    pairs = []
    for name in names:
        low = _read_rgb(os.path.join(ds, split, "low", name))
        high = _read_rgb(os.path.join(ds, split, "high", name))
        if low.shape != high.shape:
            raise ValueError(
                f"Ukuran low != high pada {name}: {low.shape} vs {high.shape}"
            )
        pairs.append({"name": name, "low": low, "high": high})
    return pairs


# ---------------------------------------------------------------------------
# Uji cepat: jalankan dengan `python src/dataset.py`
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Uji loader dataset LOL")
    print(f"  Dataset dir : {get_dataset_dir()}")

    for split in ["eval15", "our485"]:
        try:
            names = list_image_names(split)
            print(f"  {split:<8}: {len(names)} pasang citra (contoh: {names[:3]})")
        except ValueError as e:
            print(f"  {split:<8}: TIDAK TERSEDIA -> {e}")

    pairs = load_pairs("eval15")
    p = pairs[0]
    print(f"  Contoh pair : {p['name']}")
    print(f"    low  shape={p['low'].shape} dtype={p['low'].dtype} "
          f"min={p['low'].min()} max={p['low'].max()}")
    print(f"    high shape={p['high'].shape} dtype={p['high'].dtype} "
          f"min={p['high'].min()} max={p['high'].max()}")
