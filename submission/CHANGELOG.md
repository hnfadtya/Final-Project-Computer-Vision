# CHANGELOG

Catat setiap bug, perbaikan, run gagal, dan run ulang di sini (dokumen tugas: "Laporkan hasil negatif, run gagal,
dan perbaikan bug secara jujur").

## Format

```
## YYYY-MM-DD HH:MM WIB — ringkasan
- Masalah:
- Dampak (bagian/artefak yang terpengaruh):
- Perbaikan:
- Bagian yang dijalankan ulang:
```

## Riwayat

## 2026-11-26 — Versi awal pipeline
- Notebook awal: split, preprocessing, augmentasi offline, cache fitur bertahap (chunk 250), training E1–E4 × 3 seed,
  evaluasi 7 kondisi, agregasi, visualisasi, mode VERIFY, checksum.
- Pipeline diuji end-to-end di luar Colab hanya sebagai uji fungsi; **hasil yang dinilai berasal dari run Google Colab**.

## 2026-11-26 — Run utama di Google Colab (mode TRAIN, GPU T4)
- Seluruh pipeline berjalan tanpa error, sesi tidak terputus, tidak ada run yang diulang.
- Kendala satu-satunya: waktu tunggu untuk mendapatkan runtime T4 pada akun gratis.
- Mode VERIFY berhasil (prediksi, metrik, dan checksum cocok).
- Catatan: metrik dari run Colab identik dengan uji fungsi lokal (CPU) pada seluruh 84 baris.

## 2026-11-26 — Tambahan analisis dan perbaikan tampilan gambar (tanpa mengubah hasil)
- Masalah: (1) gambar `fig_first12_test.png` terlalu tinggi untuk laporan dua kolom; (2) judul `fig_misclassified.png`
  bertumpuk dengan judul tiap citra; (3) analisis precision ≫ recall pada rotasi butuh distribusi prediksi per kelas.
- Perbaikan: menambah `figures/fig_first12_test_compact.png` (baris = kondisi, kolom = sampel), memperbaiki layout
  `fig_misclassified.png`, menambah `figures/tables/table8_per_class_pred_recall.csv`, dan menambah sel opsional untuk
  memperbarui salinan notebook + `checksums.sha256`.
- Dampak: tidak ada perubahan pada split, cache, checkpoint, `metrics.csv`, atau `predictions.csv`.
- Bagian yang dijalankan ulang: notebook mode VERIFY (menghasilkan ulang tabel/gambar dari artefak yang ada), lalu sel
  pembaruan notebook + checksum.

<!-- Tambahkan entri baru di bawah ini (mis. sesi Colab terputus, OOM, perbaikan bug). -->
