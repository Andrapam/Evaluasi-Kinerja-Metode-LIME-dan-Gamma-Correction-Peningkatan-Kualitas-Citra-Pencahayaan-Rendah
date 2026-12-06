"""Loader dataset LOL (LOw-Light) dan validasi pasangan low-high."""

import os
import glob
import cv2


# Lokasi dataset dicari naik 2 level dari file ini:
#   src/dataset.py -> PCD-LIME-GammaCorrection/ -> .../archive/lol_dataset
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(_SCRIPT_DIR)
PARENT_DIR = os.path.dirname(PROJECT_DIR)


def get_dataset_dir():
    """Kembalikan path root dataset LOL (bisa di-set lewat env LOL_DATASET)."""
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
    """Baca citra (cv2.imread untuk I/O) lalu konversi BGR -> RGB murni numpy."""
    img = cv2.imread(path)
    if img is None:
        raise IOError(f"Gagal membaca citra: {path}")
    return img[:, :, ::-1].copy()


def load_pairs(split="eval15"):
    """Muat semua pasangan low-high pada split tertentu.

    Return: list[dict] dengan key {"name", "low", "high"} (ndarray uint8 RGB).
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


if __name__ == "__main__":
    print(f"Dataset dir: {get_dataset_dir()}")
    for split in ["eval15", "our485"]:
        try:
            names = list_image_names(split)
            print(f"  {split:<8}: {len(names)} pasang citra")
        except ValueError as e:
            print(f"  {split:<8}: TIDAK TERSEDIA -> {e}")
