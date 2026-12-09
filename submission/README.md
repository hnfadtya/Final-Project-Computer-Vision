# 13523041_FinalCV — Transfer Learning pada Data Terbatas dan Gangguan Visual

IF5152 Computer Vision — Proyek Akhir Individu, Semester 1 2026/2027.

| | |
|---|---|
| NIM | 13523041 |
| Kartu | **K05** — ResNet-18 · 160×160 · augmentasi training Blur + Rotation |
| Platform | Google Colab (gratis), PyTorch + torchvision |
| Dataset | CIFAR-10 (`torchvision.datasets.CIFAR10`), subset terkontrol |

## Cache fitur (Google Drive)

Cache fitur **tidak** dimasukkan ke ZIP. Tautan viewer:

> [`13523041_FinalCV_feature_cache/`](https://drive.google.com/drive/folders/1KXSjqHdV0z_JNfBydLG7hRx_OB4iPZ-O?usp=sharing)

Isi: 10 cache (`train_clean`, `train_aug`, `val_clean`, `test_bersih`, `test_gelap_ringan`, `test_gelap_sedang`,
`test_blur_ringan`, `test_blur_sedang`, `test_rotasi_ringan`, `test_rotasi_sedang`). Tiap folder berisi
`<nama>.npz` (fitur float32 512-d + `sample_id`, `original_index`, `label`), `meta.json`, chunk ≤250 citra,
`progress.json`, dan untuk `train_aug` juga `aug_params.csv` (parameter augmentasi per sampel).

## Isi folder

| Berkas | Isi |
|---|---|
| `notebook_colab.ipynb` | Pipeline lengkap; mode `TRAIN` dan `VERIFY` |
| `split_manifest.csv` | 2.500 baris: 1.000 train penuh (250 `is_low_data`), 500 validation, 1.000 test |
| `experiment_manifest.csv` | 12 run (E1–E4 × seed 11/22/33) |
| `metrics.csv` | 84 baris (12 checkpoint × 7 kondisi test) |
| `predictions.csv` | 84.000 baris, probabilitas `p0..p9` (8 desimal) |
| `environment.json` | Versi library, perangkat, waktu mulai/selesai |
| `checksums.sha256` | SHA-256 notebook, manifest, checkpoint, dan cache fitur |
| `checkpoints/` | `E{1-4}_seed{11,22,33}.pt` + `init_head_seed*.pt` (bobot awal head per seed) |
| `logs/` | `train_log.csv` (loss & val macro-F1 per epoch), `run_log_*.txt` |
| `figures/` | Gambar laporan; `figures/tables/` berisi tabel CSV |

## Cara menjalankan

1. Buka `notebook_colab.ipynb` di Google Colab, pilih runtime GPU T4 (CPU juga bisa).
2. **TRAIN**: set `MODE = "TRAIN"` lalu *Run all*. Drive akan di-mount; artefak ditulis ke
   `MyDrive/Semester-7/CompVis/Final-Project/13523041_FinalCV/` dan cache ke
   `MyDrive/Semester-7/CompVis/Final-Project/13523041_FinalCV_feature_cache/`.
   Bila sesi putus, jalankan ulang: cache yang sudah selesai (per chunk) dilewati.
3. **VERIFY**: pastikan folder hasil dan cache ada di Drive, set `MODE = "VERIFY"`, lalu *Run all*.
   Notebook memeriksa split terhadap manifest, memuat cache + checkpoint, menghitung ulang prediksi dan
   metrik tanpa training, membandingkannya dengan `predictions.csv`/`metrics.csv`, dan memeriksa checksum.

## Keputusan implementasi (bagian yang tidak dirinci dokumen)

- Urutan baris `split_manifest.csv` dan semua cache: per subset (`train_full`, `val`, `test`), lalu `original_index` menaik.
  "Dua belas sampel test pertama" = 12 baris test pertama pada urutan ini.
- `sample_id = <official_split>_<original_index:05d>`, mis. `test_00012`.
- Augmentasi training: **kedua** operasi kartu diterapkan berurutan (blur → rotation) pada setiap citra train.
  Parameter diambil dari `np.random.default_rng(2026 + original_index)` dengan urutan `sigma ~ U(0.3, 1.0)` lalu
  `angle ~ U(-10, 10)`.
- Augmentasi dan gangguan diterapkan pada tensor float [0,1] hasil resize, sebelum normalisasi; rotasi `fill=0` (hitam).
  Sudut positif = berlawanan arah jarum jam (konvensi `torchvision`).
- Linear head dilatih di CPU (fitur sudah di-cache) agar deterministik; backbone dijalankan di GPU bila tersedia.
- `n_train` pada E2/E4 = jumlah citra unik (250/1.000); setiap batch berisi pasangan fitur bersih + augmentasi.

## Penggunaan AI

| Alat | Tujuan | Bagian yang dibantu | Verifikasi |
|---|---|---|---|
| Claude Code (Claude Opus 5.5) | Memahami spesifikasi tugas; menulis kode | Ringkasan kebutuhan dari dokumen tugas; kerangka dan implementasi kode notebook (split, preprocessing, augmentasi, cache fitur, training head, evaluasi, agregasi, visualisasi, mode VERIFY, checksum); template README/CHANGELOG | Kode dibaca ulang dan dicocokkan dengan dokumen tugas; pipeline dijalankan penuh di Google Colab (mode TRAIN), lalu mode VERIFY lolos (prediksi, metrik, dan checksum cocok) |

Semua kode telah saya baca, jalankan, dan dapat saya jelaskan. Semua angka laporan diambil dari CSV di folder ini.
