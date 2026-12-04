# Evaluasi Kinerja Metode LIME dan Gamma Correction dalam Peningkatan Kualitas Citra Pencahayaan Rendah

> ✅ **Status: Selesai.** Semua modul (Gamma Correction, LIME, PSNR/SSIM, ringkasan, visualisasi) sudah diimplementasikan dan berjalan.

Final Project — Pengolahan Citra Digital (PCD)
Kelas A, Kelompok 5 — Informatika, Universitas Sebelas Maret.

## Anggota Kelompok

| NIM | Nama |
|---|---|
| L0124147 | Andradhi Bondan |
| L0124131 | Jauhar Mufid |
| L0124156 | Salman Abdussalam |
| L0124004 | Argya Seno |

## Deskripsi

Proyek ini membandingkan dua metode peningkatan kualitas citra low-light yang
berbasis matematika (non deep learning):

1. **LIME** — Low-Light Image Enhancement via Illumination Map Estimation.
2. **Gamma Correction** — transformasi intensitas `s = c · (r/255)^γ`.

Kualitas hasil diukur dengan metrik **PSNR** (Peak Signal-to-Noise Ratio) dan
**SSIM** (Structural Similarity Index Measure) terhadap citra *ground truth*.

## Dataset

Menggunakan dataset **LOL (LOw-Light)** — Soumik Rakshit:

- URL: https://www.kaggle.com/datasets/soumikrakshit/lol-dataset
- Struktur:
  - `our485/` : 485 pasang citra (low/high) untuk training — **tidak di-commit**,
    silakan unduh manual dan letakkan di `dataset/our485/`.
  - `eval15/` : 15 pasang citra (low/high) untuk evaluasi — disertakan di repo.

> Pastikan struktur akhir menjadi:
> ```
> dataset/
> ├── eval15/
> │   ├── low/    (15 file .png)
> │   └── high/   (15 file .png)
> └── our485/
>     ├── low/    (485 file .png, dari Kaggle)
>     └── high/   (485 file .png, dari Kaggle)
> ```

## Instalasi

```bash
pip install -r requirements.txt
```

## Struktur Proyek

```
PCD-LIME-GammaCorrection/
├── README.md
├── requirements.txt
├── .gitignore
├── dataset/
│   └── eval15/            (low + high)
├── src/
│   ├── dataset.py         # loader & validasi pasangan low-high     ✅
│   ├── metrics.py         # fungsi PSNR & SSIM (dipakai semua modul) ✅
│   ├── gamma_correction.py# metode gamma correction + evaluasi      ✅
│   ├── lime.py            # metode LIME + evaluasi                  ✅
│   ├── experiment.py      # gabungkan semua hasil jadi ringkasan    ✅
│   └── visualize.py       # plot perbandingan untuk paper/PPT       ✅
└── results/
    ├── gamma_results.csv
    ├── lime_results.csv
    ├── summary.csv
    └── comparison_plot.png
```

## Cara Menjalankan

```bash
# 1) Gamma correction + evaluasi PSNR/SSIM
python src/gamma_correction.py

# 2) LIME + evaluasi PSNR/SSIM
python src/lime.py

# 3) Gabungkan hasil & cetak ringkasan perbandingan
python src/experiment.py

# 4) Visualisasi perbandingan citra
python src/visualize.py
```

## Kontrak Fungsi Antar Modul

Nama fungsi berikut adalah KESEPAKATAN TIM — wajib dipakai supaya modul saling
tersambung tanpa bentrok.

```python
# dataset.py (Argya)
def load_pairs(split="eval15"): ...   # -> list[dict]: {"name", "low", "high"}

# metrics.py (Salman)
def psnr(img1, img2): ...             # -> float (dB)
def ssim(img1, img2): ...             # -> float (0-1)

# gamma_correction.py (Andradhi)
def gamma_correct(img, gamma, c=255.0): ...   # -> ndarray uint8

# lime.py (Jauhar)  — NAMA WAJIB: enhance_lime
def enhance_lime(img): ...            # -> ndarray uint8 RGB hasil enhancement
```

> ⚠️ **PENTING:** `visualize.py` (Argya) memanggil `from lime import enhance_lime`.
> Jauhar harus menulis fungsi dengan nama persis **`enhance_lime(img)`**.

## Pembagian Tugas

| Anggota | Modul |
|---|---|
| Andradhi Bondan | `src/gamma_correction.py` |
| Jauhar Mufid | `src/lime.py` |
| Salman Abdussalam | `src/metrics.py`, `src/experiment.py` |
| Argya Seno | `src/dataset.py`, `src/visualize.py`, setup repo |

## Hasil

Evaluasi pada 15 citra `eval15` (dataset LOL):

| Metode | PSNR rata-rata (dB) | SSIM rata-rata |
|---|---|---|
| Tanpa enhancement (baseline) | 7.7733 | 0.1917 |
| Gamma Correction (γ=0.3) | 16.6408 | 0.6406 |
| LIME | 17.0245 | 0.4446 |

> **Temuan utama:** tidak ada pemenang mutlak.
> - **LIME unggul di PSNR** (17.02 vs 16.64 dB) — lebih akurat secara angka/piksel.
> - **Gamma Correction unggul di SSIM** (0.6406 vs 0.4446) — struktur citra lebih terjaga.
> - LIME memperkuat noise di area gelap (membagi dengan illumination map kecil), sehingga SSIM-nya turun meski lebih terang.
