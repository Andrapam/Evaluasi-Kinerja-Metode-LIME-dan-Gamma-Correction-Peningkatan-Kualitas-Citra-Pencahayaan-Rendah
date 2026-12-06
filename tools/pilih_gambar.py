"""GUI pemilih gambar (Tkinter) -> proses satu gambar Gamma + LIME."""

import os
import sys
import threading

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

import tkinter as tk
from tkinter import messagebox, ttk

from dataset import list_image_names
from proses_satu import proses_satu


class PilihGambarApp:
    def __init__(self, root, split="eval15"):
        self.root = root
        self.split = split
        self.nama_gambar = list_image_names(split)

        root.title("Pilih Gambar - Evaluasi Gamma vs LIME")
        root.geometry("480x520")

        tk.Label(root, text="Pilih nama gambar (dataset LOL - eval15):",
                 anchor="w").pack(fill="x", padx=12, pady=(12, 4))

        frame = tk.Frame(root)
        frame.pack(fill="both", expand=True, padx=12, pady=4)

        scrollbar = tk.Scrollbar(frame, orient="vertical")
        self.listbox = tk.Listbox(frame, yscrollcommand=scrollbar.set,
                                  font=("Consolas", 11))
        scrollbar.config(command=self.listbox.yview)

        for nama in self.nama_gambar:
            self.listbox.insert("end", nama)

        self.listbox.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        self.btn_proses = tk.Button(root, text="Proses Gambar Terpilih",
                                    command=self.proses, height=2)
        self.btn_proses.pack(fill="x", padx=12, pady=8)

        self.lbl_status = tk.Label(root, text="Pilih satu gambar, lalu klik Proses.",
                                   anchor="w", fg="gray")
        self.lbl_status.pack(fill="x", padx=12)

        self.txt_hasil = tk.Text(root, height=7, state="disabled")
        self.txt_hasil.pack(fill="x", padx=12, pady=(8, 12))

    def proses(self):
        pilihan = self.listbox.curselection()
        if not pilihan:
            messagebox.showwarning("Belum memilih", "Pilih gambar dulu.")
            return

        nama = self.listbox.get(pilihan[0])
        self.btn_proses.config(state="disabled")
        self.lbl_status.config(text=f"Memproses {nama} (LIME butuh waktu)...", fg="blue")
        self.root.update_idletasks()

        threading.Thread(target=self._jalankan, args=(nama,), daemon=True).start()

    def _jalankan(self, nama):
        try:
            out_path, info = proses_satu(nama)
            teks = (f"Gambar : {nama}\n"
                    f"Output : {out_path}\n\n"
                    f"Gamma  : PSNR {info['gamma_psnr']:.4f} dB | "
                    f"SSIM {info['gamma_ssim']:.4f}\n"
                    f"LIME   : PSNR {info['lime_psnr']:.4f} dB | "
                    f"SSIM {info['lime_ssim']:.4f}\n")
            self._selesai(f"Selesai memproses {nama}", teks)
        except Exception as e:
            self._selesai("Terjadi kesalahan", f"Error: {e}")

    def _selesai(self, status, teks):
        self.btn_proses.config(state="normal")
        self.lbl_status.config(text=status, fg="green")
        self.txt_hasil.config(state="normal")
        self.txt_hasil.delete("1.0", "end")
        self.txt_hasil.insert("1.0", teks)
        self.txt_hasil.config(state="disabled")


def main():
    root = tk.Tk()
    PilihGambarApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
