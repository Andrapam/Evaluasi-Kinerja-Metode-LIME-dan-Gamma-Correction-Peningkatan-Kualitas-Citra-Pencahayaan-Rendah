# Evaluasi Kinerja Metode LIME dan Gamma Correction

Perbandingan dua metode peningkatan kualitas citra pencahayaan rendah, yaitu
**LIME** (Low-Light Image Enhancement via Illumination Map Estimation) dan
**Gamma Correction**. Kualitas hasil diukur terhadap citra ground truth
menggunakan **PSNR** (Peak Signal-to-Noise Ratio) dan **SSIM** (Structural
Similarity Index Measure).

Final Project Pengolahan Citra Digital - Kelas A, Kelompok 5, Informatika,
Universitas Sebelas Maret.

## Anggota

| NIM | Nama |
|---|---|
| L0124147 | Andradhi Bondan Pamungkas |
| L0124131 | Jauhar Mufid |
| L0124156 | Salman Abdussalam |
| L0124004 | Argya Seno Ahmadi Rizqullah |

## Dataset

Menggunakan dataset LOL (LOw-Light) oleh Soumik Rakshit:
https://www.kaggle.com/datasets/soumikrakshit/lol-dataset

- `eval15/` — 15 pasang citra uji (low/high), disertakan di repo.
- `our485/` — 485 pasang citra latih, tidak disertakan karena ukurannya besar.
  Unduh dari Kaggle lalu letakkan di `dataset/our485/` jika diperlukan.

## Menjalankan Program

Pasang dependensi:

```bash
pip install -r requirements.txt
```

Menjalankan seluruh tahap sekaligus (menu interaktif):

```bash
tools\run.bat
```

Menjalankan per modul:

```bash
python src/gamma_correction.py   # Gamma Correction + PSNR/SSIM
python src/lime.py               # LIME + PSNR/SSIM
python src/experiment.py         # Ringkasan perbandingan
python src/visualize.py          # Plot perbandingan
```

Memproses satu gambar tertentu lewat pemilih gambar (GUI):

```bash
python tools\pilih_gambar.py
```

Hasil gambar terpilih disimpan di `results/pilihan/`.

## Struktur Proyek

```
PCD-LIME-GammaCorrection/
├── README.md
├── requirements.txt
├── .gitignore
├── dataset/
│   └── eval15/                 (low + high, 15 pasang)
├── src/
│   ├── dataset.py              # loader & validasi pasangan low-high
│   ├── metrics.py              # PSNR & SSIM (pure numpy)
│   ├── gamma_correction.py     # Gamma Correction + evaluasi
│   ├── lime.py                 # LIME + evaluasi
│   ├── experiment.py           # ringkasan perbandingan
│   └── visualize.py            # plot perbandingan
├── tools/
│   ├── run.bat                 # menu: jalankan semua / pilih gambar
│   ├── pilih_gambar.py         # GUI pemilih gambar (Tkinter)
│   └── proses_satu.py          # proses satu gambar Gamma + LIME
└── results/
    ├── gamma_results.csv
    ├── lime_results.csv
    ├── summary.csv
    └── comparison_plot.png
```

## Fungsi Utama

- `load_pairs(split="eval15")` — memuat pasangan citra low/high.
- `psnr(img1, img2)` dan `ssim(img1, img2)` — metrik evaluasi.
- `gamma_correct(img, gamma, c=255.0)` — koreksi gamma.
- `enhance_lime(img)` — peningkatan citra dengan LIME.

## Pembagian Modul

| Anggota | Modul |
|---|---|
| Andradhi Bondan Pamungkas | `src/gamma_correction.py` |
| Jauhar Mufid | `src/lime.py` |
| Salman Abdussalam | `src/metrics.py`, `src/experiment.py` |
| Argya Seno Ahmadi Rizqullah | `src/dataset.py`, `src/visualize.py` |

## Hasil

Evaluasi pada 15 citra `eval15`:

| Metode | PSNR rata-rata (dB) | SSIM rata-rata |
|---|---|---|
| Tanpa enhancement (baseline) | 7.7733 | 0.1917 |
| Gamma Correction (γ = 0.3) | 16.6408 | 0.6406 |
| LIME | 17.0245 | 0.4446 |

Tidak ada metode yang unggul pada kedua metrik sekaligus. LIME memperoleh PSNR
lebih tinggi, sedangkan Gamma Correction memperoleh SSIM lebih tinggi. Kedua
metode meningkatkan kualitas citra secara signifikan dibandingkan baseline.
