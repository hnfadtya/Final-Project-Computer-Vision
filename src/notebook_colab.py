# %% [markdown]
# # IF5152 Computer Vision — Proyek Akhir Individu
# ## Transfer Learning pada Data Terbatas dan Gangguan Visual
#
# Notebook ini mengikuti protokol pada dokumen *Tugas-Akhir-CV* versi 1.0 (29 Oktober 2026).
#
# **Alur:** identitas → konfigurasi → environment & seed → dataset → split → visualisasi preprocessing/augmentasi
# → ekstraksi & cache fitur → training E1–E4 × 3 seed → evaluasi 7 kondisi test → agregasi → visualisasi → pemeriksaan artefak.
#
# **Mode**
# | Mode | Fungsi |
# |---|---|
# | `TRAIN` | Ekstraksi fitur (dapat dilanjutkan bila sesi putus) dan training 12 head, lalu evaluasi dan simpan semua artefak. |
# | `VERIFY` | Muat cache + checkpoint yang sudah ada; hitung ulang prediksi dan metrik **tanpa training**, lalu bandingkan dengan CSV tersimpan. |
#
# Jalankan di **Google Colab gratis** (Runtime → Change runtime type → T4 GPU bila tersedia; CPU juga bisa).

# %% [markdown]
# ## 1. Identitas dan Kartu

# %%
STUDENT_ID = "13523041"
CARD_ID = "K05"

# Tabel kartu (dokumen tugas, hlm. 4). Hanya kartu milik sendiri yang dipakai.
CARD_TABLE = {
    "K01": ("resnet18", 128, ["brightness", "blur"]),
    "K02": ("resnet18", 128, ["blur", "rotation"]),
    "K03": ("resnet18", 128, ["rotation", "brightness"]),
    "K04": ("resnet18", 160, ["brightness", "blur"]),
    "K05": ("resnet18", 160, ["blur", "rotation"]),
    "K06": ("resnet18", 160, ["rotation", "brightness"]),
    "K07": ("mobilenet_v2", 128, ["brightness", "blur"]),
    "K08": ("mobilenet_v2", 128, ["blur", "rotation"]),
    "K09": ("mobilenet_v2", 128, ["rotation", "brightness"]),
    "K10": ("mobilenet_v2", 160, ["brightness", "blur"]),
    "K11": ("mobilenet_v2", 160, ["blur", "rotation"]),
    "K12": ("mobilenet_v2", 160, ["rotation", "brightness"]),
}
BACKBONE, INPUT_SIZE, CARD_AUGS = CARD_TABLE[CARD_ID]

# "TRAIN" = ekstraksi + training + evaluasi; "VERIFY" = hitung ulang dari artefak tanpa training.
MODE = "TRAIN"
assert MODE in ("TRAIN", "VERIFY")

print(f"Student {STUDENT_ID} | Card {CARD_ID} | backbone={BACKBONE} | input={INPUT_SIZE}x{INPUT_SIZE} | aug={CARD_AUGS} | MODE={MODE}")

# %% [markdown]
# ## 2. Konfigurasi
# Semua nilai di bawah adalah **nilai wajib** dari dokumen tugas. Tidak ada pencarian hyperparameter.
#
# Lokasi penyimpanan:
# * `OUT_DIR` — isi folder ZIP `NIM_FinalCV/` (di Google Drive).
# * `CACHE_DIR` — cache fitur (di Google Drive, **tidak** masuk ZIP; bagikan tautan viewer di README).

# %%
import os, sys
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # harus sebelum CUDA diinisialisasi (reproducibility)

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    # Folder proyek di Google Drive (semua artefak + cache disimpan di sini)
    DRIVE_ROOT = "/content/drive/MyDrive/Semester-7/CompVis/Final-Project"
    DATA_DIR = "/content/data"  # dataset di storage lokal sesi (lebih cepat, tidak masuk ZIP)
else:
    DRIVE_ROOT = os.environ.get("FINALCV_ROOT", os.path.abspath("./_local_drive"))
    DATA_DIR = os.path.join(DRIVE_ROOT, "_data")

OUT_DIR = os.path.join(DRIVE_ROOT, f"{STUDENT_ID}_FinalCV")
CACHE_DIR = os.path.join(DRIVE_ROOT, f"{STUDENT_ID}_FinalCV_feature_cache")
CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
LOG_DIR = os.path.join(OUT_DIR, "logs")
FIG_DIR = os.path.join(OUT_DIR, "figures")
TAB_DIR = os.path.join(FIG_DIR, "tables")
# Lokasi notebook ini di Drive (disalin ke OUT_DIR dan di-checksum). Simpan notebook di folder proyek.
NOTEBOOK_SRC = os.path.join(DRIVE_ROOT, "notebook_colab.ipynb")
for d in (OUT_DIR, CACHE_DIR, CKPT_DIR, LOG_DIR, FIG_DIR, TAB_DIR, DATA_DIR):
    os.makedirs(d, exist_ok=True)

WEIGHTS_NAME = "IMAGENET1K_V1"
SPLIT_SEED = 2026          # train/val: default_rng(2026 + class_id)
TEST_SPLIT_SEED = 3026     # test:      default_rng(3026 + class_id)
AUG_SEED_BASE = 2026       # augmentasi: default_rng(2026 + original_index)
TRAIN_SEEDS = [11, 22, 33]
SHUFFLE_SEED_OFFSET = 1000 # generator shuffle = training_seed + 1000

N_CLASSES = 10
FULL_PER_CLASS, VAL_PER_CLASS, LOW_PER_CLASS, TEST_PER_CLASS = 100, 50, 25, 100

OPTIMIZER_NAME = "Adam"
LR = 1e-3
WEIGHT_DECAY = 0.0
BATCH_SIZE = 64
EPOCHS = 30

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

CHUNK_SIZE = 250       # maksimum 250 citra per chunk cache
EXTRACT_BATCH = 64     # diturunkan otomatis 64→32→16→8 bila out-of-memory

# Rentang augmentasi training (per kartu)
AUG_RANGES = {
    "brightness": (0.7, 1.3),   # adjust_brightness factor ~ U(0.7, 1.3)
    "blur": (0.3, 1.0),         # gaussian_blur kernel=5, sigma ~ U(0.3, 1.0)
    "rotation": (-10.0, 10.0),  # rotate angle ~ U(-10, +10), bilinear, fill=0
}
BLUR_KERNEL = 5

# Eksperimen wajib
EXPERIMENTS = {
    "E1": {"n_per_class": LOW_PER_CLASS, "aug": False},
    "E2": {"n_per_class": LOW_PER_CLASS, "aug": True},
    "E3": {"n_per_class": FULL_PER_CLASS, "aug": False},
    "E4": {"n_per_class": FULL_PER_CLASS, "aug": True},
}

# Uji ketahanan: satu gangguan per kondisi, dimulai dari citra bersih yang sudah di-resize
TEST_CONDITIONS = {
    "bersih": None,
    "gelap_ringan": ("brightness", 0.8),
    "gelap_sedang": ("brightness", 0.6),
    "blur_ringan": ("blur", 0.6),
    "blur_sedang": ("blur", 1.2),
    "rotasi_ringan": ("rotation", 10.0),
    "rotasi_sedang": ("rotation", 20.0),
}
CORRUPTIONS = [c for c in TEST_CONDITIONS if c != "bersih"]

# Contoh untuk gambar kualitatif (12 sampel test pertama & contoh kesalahan)
FIG_EXP, FIG_SEED = "E4", 11

print("OUT_DIR  :", OUT_DIR)
print("CACHE_DIR:", CACHE_DIR)

# %% [markdown]
# ## 3. Environment dan Seed

# %%
import json, time, math, random, hashlib, platform, shutil, datetime, copy, glob, zipfile
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode
from torch.utils.data import TensorDataset, DataLoader
import sklearn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib
import matplotlib.pyplot as plt

def now_iso():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=7))).isoformat(timespec="seconds")

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HEAD_DEVICE = torch.device("cpu")  # linear head dilatih di CPU: cepat dan deterministik

RUN_LOG = os.path.join(LOG_DIR, f"run_log_{MODE.lower()}.txt")
def log(msg: str):
    line = f"[{now_iso()}] {msg}"
    print(line)
    with open(RUN_LOG, "a") as f:
        f.write(line + "\n")

ENV = {
    "student_id": STUDENT_ID,
    "card_id": CARD_ID,
    "mode": MODE,
    "platform": "Google Colab (free)" if IN_COLAB else f"local ({platform.platform()})",
    "python": platform.python_version(),
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "numpy": np.__version__,
    "scikit_learn": sklearn.__version__,
    "pandas": pd.__version__,
    "matplotlib": matplotlib.__version__,
    "cuda_available": torch.cuda.is_available(),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "cuda_version": torch.version.cuda,
    "cpu": platform.processor() or platform.machine(),
    "cpu_count": os.cpu_count(),
    "feature_device": str(DEVICE),
    "head_device": str(HEAD_DEVICE),
    "start_time": now_iso(),
    "end_time": None,
}
log(f"Run start | MODE={MODE} | device={DEVICE} | torch={torch.__version__} | torchvision={torchvision.__version__}")
print(json.dumps(ENV, indent=2))

# %% [markdown]
# ## 4. Unduh Dataset
# `torchvision.datasets.CIFAR10` — split train resmi (50.000) dan test resmi (10.000).

# %%
train_ds = torchvision.datasets.CIFAR10(DATA_DIR, train=True, download=True)
test_ds = torchvision.datasets.CIFAR10(DATA_DIR, train=False, download=True)
CLASS_NAMES = list(train_ds.classes)
train_targets = np.asarray(train_ds.targets)
test_targets = np.asarray(test_ds.targets)
assert len(train_ds) == 50000 and len(test_ds) == 10000
assert CLASS_NAMES == list(test_ds.classes)
log(f"CIFAR-10 loaded. classes={CLASS_NAMES}")

def get_pil(official_split: str, original_index: int):
    ds = train_ds if official_split == "train" else test_ds
    img, label = ds[int(original_index)]
    return img.convert("RGB"), int(label)

# %% [markdown]
# ## 5. Buat dan Periksa Split
# Algoritma wajib:
# 1. Muat split train resmi; kelompokkan indeks per `class_id` dan urutkan menaik.
# 2. Per kelas: `rng = np.random.default_rng(2026 + class_id)`; `perm = rng.permutation(idx)`.
# 3. `perm[:100]` → train penuh; `perm[100:150]` → validation; 25 indeks pertama train penuh → train terbatas.
# 4. Test resmi: ulangi dengan `default_rng(3026 + class_id)`; ambil 100 pertama per kelas.
#
# Baris manifest diurutkan per subset lalu `original_index` menaik; urutan ini dipakai untuk semua cache.
# `sample_id = <official_split>_<original_index:05d>`.

# %%
SPLIT_COLS = ["sample_id", "official_split", "original_index", "class_id", "subset", "is_low_data"]

def build_split() -> pd.DataFrame:
    rows = []
    for c in range(N_CLASSES):
        idx = np.sort(np.flatnonzero(train_targets == c))
        rng = np.random.default_rng(SPLIT_SEED + c)
        perm = rng.permutation(idx)
        full = perm[:FULL_PER_CLASS]
        val = perm[FULL_PER_CLASS:FULL_PER_CLASS + VAL_PER_CLASS]
        low = {int(i) for i in full[:LOW_PER_CLASS]}
        rows += [("train", int(i), c, "train_full", int(i) in low) for i in full]
        rows += [("train", int(i), c, "val", False) for i in val]
    for c in range(N_CLASSES):
        idx = np.sort(np.flatnonzero(test_targets == c))
        rng = np.random.default_rng(TEST_SPLIT_SEED + c)
        perm = rng.permutation(idx)
        rows += [("test", int(i), c, "test", False) for i in perm[:TEST_PER_CLASS]]
    df = pd.DataFrame(rows, columns=["official_split", "original_index", "class_id", "subset", "is_low_data"])
    df.insert(0, "sample_id", [f"{s}_{i:05d}" for s, i in zip(df.official_split, df.original_index)])
    order = {"train_full": 0, "val": 1, "test": 2}
    df = df.sort_values(["subset", "original_index"], key=lambda s: s.map(order) if s.name == "subset" else s)
    return df.reset_index(drop=True)[SPLIT_COLS]

split_df = build_split()
SPLIT_PATH = os.path.join(OUT_DIR, "split_manifest.csv")

# --- Pemeriksaan ---
tr = split_df[split_df.subset == "train_full"]
va = split_df[split_df.subset == "val"]
te = split_df[split_df.subset == "test"]
lo = tr[tr.is_low_data]
assert len(tr) == 1000 and len(va) == 500 and len(te) == 1000 and len(lo) == 250
assert (tr.groupby("class_id").size() == FULL_PER_CLASS).all()
assert (va.groupby("class_id").size() == VAL_PER_CLASS).all()
assert (lo.groupby("class_id").size() == LOW_PER_CLASS).all()
assert (te.groupby("class_id").size() == TEST_PER_CLASS).all()
assert set(tr.original_index).isdisjoint(set(va.original_index)), "train dan validation beririsan"
assert (tr.official_split == "train").all() and (va.official_split == "train").all() and (te.official_split == "test").all()
assert split_df.sample_id.is_unique
assert (train_targets[tr.original_index] == tr.class_id).all() and (train_targets[va.original_index] == va.class_id).all()
assert (test_targets[te.original_index] == te.class_id).all()

if MODE == "TRAIN" and not os.path.exists(SPLIT_PATH):
    split_df.to_csv(SPLIT_PATH, index=False)
    log("split_manifest.csv written")
saved_split = pd.read_csv(SPLIT_PATH)
assert saved_split.equals(split_df), "split_manifest.csv tersimpan TIDAK sama dengan hasil algoritma split!"
log("Split check PASSED (regenerated split == split_manifest.csv)")

# Tabel 1: jumlah sampel per split dan kelas
table1 = pd.DataFrame({
    "class_id": range(N_CLASSES),
    "class_name": CLASS_NAMES,
    "train_full (E3/E4)": tr.groupby("class_id").size().values,
    "train_low (E1/E2)": lo.groupby("class_id").size().values,
    "validation": va.groupby("class_id").size().values,
    "test": te.groupby("class_id").size().values,
})
table1.loc[len(table1)] = ["", "TOTAL", len(tr), len(lo), len(va), len(te)]
table1.to_csv(os.path.join(TAB_DIR, "table1_split_counts.csv"), index=False)
table1

# %% [markdown]
# ## 6. Preprocessing dan Augmentasi
# **Preprocessing:** RGB → `to_tensor` (0–1) → resize langsung ke `INPUT_SIZE` (bilinear, `antialias=True`) → normalisasi ImageNet.
# Tidak ada crop, flip, MixUp, CutMix.
#
# **Augmentasi training (offline, satu versi tetap per citra):**
# `rng = np.random.default_rng(2026 + original_index)`; parameter diambil berurutan sesuai urutan operasi kartu,
# kedua operasi kartu diterapkan berurutan setelah resize dan sebelum normalisasi. Parameter per sampel disimpan di metadata cache.

# %%
def load_resized(official_split: str, original_index: int) -> torch.Tensor:
    """Citra RGB → tensor float [0,1] → resize ke INPUT_SIZE (bilinear, antialias). Belum dinormalisasi."""
    img, _ = get_pil(official_split, original_index)
    t = TF.to_tensor(img)
    return TF.resize(t, [INPUT_SIZE, INPUT_SIZE], interpolation=InterpolationMode.BILINEAR, antialias=True)

def normalize(t: torch.Tensor) -> torch.Tensor:
    return TF.normalize(t, IMAGENET_MEAN, IMAGENET_STD)

def sample_aug_params(original_index: int) -> dict:
    rng = np.random.default_rng(AUG_SEED_BASE + int(original_index))
    p = {}
    for op in CARD_AUGS:
        lo_, hi_ = AUG_RANGES[op]
        key = {"brightness": "brightness_factor", "blur": "blur_sigma", "rotation": "rotation_deg"}[op]
        p[key] = float(rng.uniform(lo_, hi_))
    return p

def op_brightness(t, factor): return TF.adjust_brightness(t, factor)
def op_blur(t, sigma): return TF.gaussian_blur(t, kernel_size=[BLUR_KERNEL, BLUR_KERNEL], sigma=[sigma, sigma])
def op_rotate(t, angle): return TF.rotate(t, angle, interpolation=InterpolationMode.BILINEAR, fill=0)

def apply_aug(t: torch.Tensor, p: dict) -> torch.Tensor:
    for op in CARD_AUGS:
        if op == "brightness": t = op_brightness(t, p["brightness_factor"])
        elif op == "blur":     t = op_blur(t, p["blur_sigma"])
        elif op == "rotation": t = op_rotate(t, p["rotation_deg"])
    return t

def apply_corruption(t: torch.Tensor, condition: str) -> torch.Tensor:
    spec = TEST_CONDITIONS[condition]
    if spec is None:
        return t
    kind, v = spec
    if kind == "brightness": return op_brightness(t, v)
    if kind == "blur":       return op_blur(t, v)
    if kind == "rotation":   return op_rotate(t, v)
    raise ValueError(kind)

def to_img(t: torch.Tensor):
    return t.clamp(0, 1).permute(1, 2, 0).numpy()

# Visualisasi: 6 citra train (asli 32x32, resize bersih, augmentasi)
demo = tr.groupby("class_id").head(1).head(6)
fig, axes = plt.subplots(3, len(demo), figsize=(2.4 * len(demo), 7.6))
for j, r in enumerate(demo.itertuples()):
    pil, _ = get_pil(r.official_split, r.original_index)
    clean = load_resized(r.official_split, r.original_index)
    p = sample_aug_params(r.original_index)
    aug = apply_aug(clean, p)
    axes[0, j].imshow(pil); axes[0, j].set_title(f"{CLASS_NAMES[r.class_id]}\nasli 32x32", fontsize=9)
    axes[1, j].imshow(to_img(clean)); axes[1, j].set_title(f"resize {INPUT_SIZE}", fontsize=9)
    axes[2, j].imshow(to_img(aug)); axes[2, j].set_title(", ".join(f"{k.split('_')[-1]}={v:.2f}" for k, v in p.items()), fontsize=8)
    for a in axes[:, j]: a.axis("off")
fig.suptitle(f"Preprocessing dan augmentasi kartu {CARD_ID} ({' + '.join(CARD_AUGS)})")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig_preprocessing_augmentation.png"), dpi=150)
plt.show()

# Visualisasi: satu citra test pada 7 kondisi
r0 = te.iloc[0]
base = load_resized(r0.official_split, r0.original_index)
fig, axes = plt.subplots(1, len(TEST_CONDITIONS), figsize=(2.3 * len(TEST_CONDITIONS), 2.8))
for a, cond in zip(axes, TEST_CONDITIONS):
    a.imshow(to_img(apply_corruption(base, cond))); a.set_title(cond, fontsize=9); a.axis("off")
fig.suptitle(f"Tujuh kondisi test — {r0.sample_id} ({CLASS_NAMES[r0.class_id]})")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig_test_conditions.png"), dpi=150)
plt.show()

# %% [markdown]
# ## 7. Ekstraksi dan Penyimpanan Fitur
# * Backbone pretrained `IMAGENET1K_V1`, head bawaan dihapus (`fc`/`classifier` → `Identity`), semua parameter dibekukan.
# * `model.eval()` + `torch.inference_mode()` — BatchNorm/dropout tetap mode evaluasi.
# * Vektor fitur diambil setelah global average pooling, sebelum classifier (ResNet-18: 512-d).
# * Disimpan float32 di Drive dalam chunk ≤250 citra beserta daftar chunk/indeks yang selesai, sehingga bisa dilanjutkan bila sesi putus.
#
# Cache: `train_clean`, `train_aug`, `val_clean`, `test_bersih`, dan enam test terganggu.

# %%
def build_backbone():
    if BACKBONE == "resnet18":
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
        m = torchvision.models.resnet18(weights=weights)
        feat_dim = m.fc.in_features
        m.fc = nn.Identity()            # keluaran avgpool+flatten, sebelum fc
    elif BACKBONE == "mobilenet_v2":
        weights = torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1
        m = torchvision.models.mobilenet_v2(weights=weights)
        feat_dim = m.last_channel
        m.classifier = nn.Identity()    # features → global average pooling → (classifier dihapus)
    else:
        raise ValueError(BACKBONE)
    assert weights.name == WEIGHTS_NAME
    for p in m.parameters():
        p.requires_grad_(False)
    m.eval()
    return m.to(DEVICE), feat_dim

backbone, FEAT_DIM = build_backbone()
assert not backbone.training and not any(p.requires_grad for p in backbone.parameters())
assert all(not mod.training for mod in backbone.modules())
log(f"Backbone {BACKBONE} ({WEIGHTS_NAME}) frozen, eval mode, feat_dim={FEAT_DIM}")

def forward_features(x: torch.Tensor) -> torch.Tensor:
    """Forward dengan fallback OOM: batch 64 → 32 → 16 → 8."""
    global EXTRACT_BATCH
    while True:
        try:
            outs = []
            with torch.inference_mode():
                for i in range(0, len(x), EXTRACT_BATCH):
                    outs.append(backbone(x[i:i + EXTRACT_BATCH].to(DEVICE)).float().cpu())
            return torch.cat(outs)
        except torch.cuda.OutOfMemoryError:
            if EXTRACT_BATCH <= 8:
                raise
            torch.cuda.empty_cache()
            EXTRACT_BATCH //= 2
            log(f"OOM → EXTRACT_BATCH={EXTRACT_BATCH}")

def cache_specs():
    specs = {
        "train_clean": (tr, None, False),
        "train_aug": (tr, None, True),
        "val_clean": (va, None, False),
    }
    for cond in TEST_CONDITIONS:
        specs[f"test_{cond}"] = (te, cond, False)
    return specs

CACHE_SPECS = cache_specs()

def cache_meta(name, df, cond, aug):
    return {
        "cache_name": name, "n": int(len(df)), "feat_dim": FEAT_DIM, "dtype": "float32",
        "backbone": BACKBONE, "weights": WEIGHTS_NAME, "input_size": INPUT_SIZE,
        "class_order": CLASS_NAMES, "test_condition": cond, "condition_params": TEST_CONDITIONS.get(cond) if cond else None,
        "augmentation": "+".join(CARD_AUGS) if aug else "none",
        "aug_ranges": {k: AUG_RANGES[k] for k in CARD_AUGS} if aug else None,
        "aug_seed": "default_rng(2026 + original_index)" if aug else None,
        "preprocessing": f"RGB -> to_tensor[0,1] -> resize {INPUT_SIZE} bilinear antialias=True -> "
                         + ("aug -> " if aug else "") + (f"{cond} -> " if cond and cond != 'bersih' else "")
                         + f"normalize mean={IMAGENET_MEAN} std={IMAGENET_STD}",
        "row_order": "split_manifest subset rows, sorted by original_index",
        "chunk_size": CHUNK_SIZE, "extraction": "model.eval() + torch.inference_mode(), frozen backbone",
        "torch": torch.__version__, "torchvision": torchvision.__version__, "numpy": np.__version__,
        "device": str(DEVICE), "created": now_iso(),
    }

def extract_cache(name, df, cond, aug):
    cdir = os.path.join(CACHE_DIR, name)
    os.makedirs(cdir, exist_ok=True)
    final_path = os.path.join(cdir, f"{name}.npz")
    if os.path.exists(final_path):
        log(f"[cache] {name}: sudah ada, dilewati")
        return
    prog_path = os.path.join(cdir, "progress.json")
    prog = json.load(open(prog_path)) if os.path.exists(prog_path) else {"done_chunks": [], "done_original_index": []}
    n_chunks = math.ceil(len(df) / CHUNK_SIZE)
    t0 = time.time()
    for k in range(n_chunks):
        cpath = os.path.join(cdir, f"chunk_{k:03d}.npz")
        if k in prog["done_chunks"] and os.path.exists(cpath):
            continue
        sub = df.iloc[k * CHUNK_SIZE:(k + 1) * CHUNK_SIZE]
        xs, aug_rows = [], []
        for r in sub.itertuples():
            t = load_resized(r.official_split, r.original_index)
            if aug:
                p = sample_aug_params(r.original_index)
                t = apply_aug(t, p)
                aug_rows.append({"sample_id": r.sample_id, "original_index": r.original_index, **p})
            if cond is not None:
                t = apply_corruption(t, cond)
            xs.append(normalize(t))
        feats = forward_features(torch.stack(xs)).numpy().astype(np.float32)
        np.savez(cpath, features=feats, sample_id=sub.sample_id.values.astype(str),
                 original_index=sub.original_index.values, label=sub.class_id.values)
        if aug:
            pd.DataFrame(aug_rows).to_csv(os.path.join(cdir, f"aug_params_chunk_{k:03d}.csv"), index=False)
        prog["done_chunks"].append(k)
        prog["done_original_index"] += [int(i) for i in sub.original_index]
        json.dump(prog, open(prog_path, "w"))
        log(f"[cache] {name}: chunk {k + 1}/{n_chunks} selesai")
    # Gabungkan chunk → satu berkas cache
    parts = [np.load(os.path.join(cdir, f"chunk_{k:03d}.npz")) for k in range(n_chunks)]
    feats = np.concatenate([p["features"] for p in parts]).astype(np.float32)
    sids = np.concatenate([p["sample_id"] for p in parts])
    assert (sids == df.sample_id.values).all() and feats.shape == (len(df), FEAT_DIM)
    np.savez(final_path, features=feats, sample_id=sids,
             original_index=np.concatenate([p["original_index"] for p in parts]),
             label=np.concatenate([p["label"] for p in parts]))
    meta = cache_meta(name, df, cond, aug)
    meta["extraction_seconds"] = round(time.time() - t0, 2)
    if aug:
        ap = pd.concat([pd.read_csv(os.path.join(cdir, f"aug_params_chunk_{k:03d}.csv")) for k in range(n_chunks)])
        ap.to_csv(os.path.join(cdir, "aug_params.csv"), index=False)
        meta["aug_params_file"] = "aug_params.csv"
    json.dump(meta, open(os.path.join(cdir, "meta.json"), "w"), indent=2)
    log(f"[cache] {name}: {feats.shape} disimpan ({meta['extraction_seconds']} s)")

def load_cache(name):
    df = CACHE_SPECS[name][0]
    z = np.load(os.path.join(CACHE_DIR, name, f"{name}.npz"))
    assert (z["sample_id"] == df.sample_id.values).all(), f"urutan cache {name} tidak sesuai manifest"
    assert (z["label"] == df.class_id.values).all()
    assert z["features"].dtype == np.float32 and z["features"].shape == (len(df), FEAT_DIM)
    return torch.from_numpy(z["features"]), torch.from_numpy(z["label"].astype(np.int64))

if MODE == "TRAIN":
    for name, (df, cond, aug) in CACHE_SPECS.items():
        extract_cache(name, df, cond, aug)

missing = [n for n in CACHE_SPECS if not os.path.exists(os.path.join(CACHE_DIR, n, f"{n}.npz"))]
assert not missing, f"Cache belum lengkap: {missing}"
FEATS = {name: load_cache(name) for name in CACHE_SPECS}
log(f"Semua {len(FEATS)} cache dimuat: " + ", ".join(f"{k}{tuple(v[0].shape)}" for k, v in FEATS.items()))

# Uji cache: ekstrak ulang beberapa sampel dan bandingkan dengan cache (konsistensi pipeline)
def spot_check(name, n=8):
    df, cond, aug = CACHE_SPECS[name]
    xs = []
    for r in df.head(n).itertuples():
        t = load_resized(r.official_split, r.original_index)
        if aug: t = apply_aug(t, sample_aug_params(r.original_index))
        if cond is not None: t = apply_corruption(t, cond)
        xs.append(normalize(t))
    f = forward_features(torch.stack(xs))
    err = (f - FEATS[name][0][:n]).abs().max().item()
    return err

for name in ["train_aug", "val_clean", "test_rotasi_sedang"]:
    err = spot_check(name)
    log(f"[spot-check] {name}: max|Δ| = {err:.2e}")
    assert err < 1e-3, f"Re-ekstraksi {name} tidak konsisten dengan cache"

# Pastikan augmentasi menghasilkan fitur yang berbeda dari bersih dan parameter tersimpan
ap = pd.read_csv(os.path.join(CACHE_DIR, "train_aug", "aug_params.csv"))
assert len(ap) == len(tr) and (ap.sample_id.values == tr.sample_id.values).all()
print(ap.describe())

# %% [markdown]
# ## 8. Training E1–E4 (3 seed × 4 eksperimen = 12 head)
# * Satu head awal per seed (`set_seed(seed)` → `nn.Linear(FEAT_DIM, 10)`), `state_dict` disimpan dan dimuat ulang untuk E1–E4.
# * Seed di-reset sebelum membuat head dan DataLoader; generator shuffle terpisah dengan seed `training_seed + 1000`.
# * E2/E4: pasangan fitur bersih & augmentasi dari `original_index` yang sama;
#   `loss = 0.5·CE(logits_clean, y) + 0.5·CE(logits_aug, y)`, satu update optimizer per batch.
# * Checkpoint: macro-F1 validation bersih tertinggi; bila seri, epoch lebih awal (perbandingan `>` ketat).

# %%
def macro_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=list(range(N_CLASSES)),
                                                 average="macro", zero_division=0)
    return {"accuracy": float(acc), "macro_precision": float(p), "macro_recall": float(r), "macro_f1": float(f)}

X_TR_CLEAN, Y_TR = FEATS["train_clean"]
X_TR_AUG, Y_TR_AUG = FEATS["train_aug"]
X_VAL, Y_VAL = FEATS["val_clean"]
assert torch.equal(Y_TR, Y_TR_AUG)  # pasangan bersih/augmentasi sejajar per original_index
LOW_MASK = torch.from_numpy(tr.is_low_data.values.astype(bool))

def init_head_path(seed): return os.path.join(CKPT_DIR, f"init_head_seed{seed}.pt")
def ckpt_rel(exp_id, seed): return f"checkpoints/{exp_id}_seed{seed}.pt"

def make_init_head(seed):
    set_seed(seed)
    head = nn.Linear(FEAT_DIM, N_CLASSES)
    torch.save(head.state_dict(), init_head_path(seed))

def train_one(exp_id, seed):
    cfg = EXPERIMENTS[exp_id]
    mask = LOW_MASK if cfg["n_per_class"] == LOW_PER_CLASS else torch.ones(len(tr), dtype=torch.bool)
    xc, y = X_TR_CLEAN[mask], Y_TR[mask]
    tensors = (xc, X_TR_AUG[mask], y) if cfg["aug"] else (xc, y)

    set_seed(seed)  # reset seed sebelum membuat head dan DataLoader
    head = nn.Linear(FEAT_DIM, N_CLASSES).to(HEAD_DEVICE)
    head.load_state_dict(torch.load(init_head_path(seed)))  # bobot awal identik untuk E1–E4
    gen = torch.Generator().manual_seed(seed + SHUFFLE_SEED_OFFSET)
    loader = DataLoader(TensorDataset(*tensors), batch_size=BATCH_SIZE, shuffle=True, generator=gen, num_workers=0)
    opt = torch.optim.Adam(head.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    ce = nn.CrossEntropyLoss()

    best = {"f1": -1.0, "epoch": None, "state": None}
    logs = []
    t0 = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        head.train()
        tot, n = 0.0, 0
        for batch in loader:
            if cfg["aug"]:
                bc, ba, by = batch
                loss = 0.5 * ce(head(bc), by) + 0.5 * ce(head(ba), by)
            else:
                bc, by = batch
                loss = ce(head(bc), by)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(by); n += len(by)
        head.eval()
        with torch.no_grad():
            vpred = head(X_VAL).argmax(1).numpy()
        vm = macro_metrics(Y_VAL.numpy(), vpred)
        improved = vm["macro_f1"] > best["f1"]  # seri → tetap epoch lebih awal
        if improved:
            best = {"f1": vm["macro_f1"], "epoch": epoch, "state": copy.deepcopy(head.state_dict())}
        logs.append({"experiment_id": exp_id, "seed": seed, "epoch": epoch, "train_loss": tot / n,
                     "val_accuracy": vm["accuracy"], "val_macro_f1": vm["macro_f1"], "is_best_so_far": improved})
    secs = time.perf_counter() - t0
    torch.save({"state_dict": best["state"], "experiment_id": exp_id, "seed": seed, "best_epoch": best["epoch"],
                "best_val_macro_f1": best["f1"], "feat_dim": FEAT_DIM, "card_id": CARD_ID, "backbone": BACKBONE},
               os.path.join(OUT_DIR, ckpt_rel(exp_id, seed)))
    row = {
        "student_id": STUDENT_ID, "card_id": CARD_ID, "experiment_id": exp_id, "seed": seed,
        "backbone": BACKBONE, "weights": WEIGHTS_NAME, "input_size": INPUT_SIZE,
        "augmentation": "+".join(CARD_AUGS) if cfg["aug"] else "none",
        "n_train": int(mask.sum()), "epochs": EPOCHS, "batch_size": BATCH_SIZE, "optimizer": OPTIMIZER_NAME,
        "learning_rate": LR, "best_epoch": best["epoch"], "checkpoint_path": ckpt_rel(exp_id, seed),
        "training_seconds": round(secs, 3),
    }
    log(f"[train] {exp_id} seed={seed} n_train={row['n_train']} best_epoch={best['epoch']} "
        f"val_macro_f1={best['f1']:.4f} ({secs:.1f}s)")
    return row, logs

EXP_MANIFEST_PATH = os.path.join(OUT_DIR, "experiment_manifest.csv")
TRAIN_LOG_PATH = os.path.join(LOG_DIR, "train_log.csv")

if MODE == "TRAIN":
    manifest_rows, all_logs = [], []
    for seed in TRAIN_SEEDS:
        make_init_head(seed)
        for exp_id in EXPERIMENTS:
            row, logs = train_one(exp_id, seed)
            manifest_rows.append(row); all_logs += logs
    exp_manifest = pd.DataFrame(manifest_rows)
    exp_manifest.to_csv(EXP_MANIFEST_PATH, index=False)
    pd.DataFrame(all_logs).to_csv(TRAIN_LOG_PATH, index=False)

exp_manifest = pd.read_csv(EXP_MANIFEST_PATH)
assert len(exp_manifest) == 12
assert all(os.path.exists(os.path.join(OUT_DIR, p)) for p in exp_manifest.checkpoint_path)
# Fairness: head awal identik untuk E1–E4 dalam satu seed (disimpan satu kali per seed)
for seed in TRAIN_SEEDS:
    assert os.path.exists(init_head_path(seed))
exp_manifest

# %% [markdown]
# ## 9. Evaluasi Test (12 checkpoint × 7 kondisi = 84 baris)
# Checkpoint hanya dipilih dari validation bersih; test hanya dipakai di sini.
# Pada mode `VERIFY`, prediksi dan metrik dihitung ulang dari cache + checkpoint lalu dibandingkan dengan CSV tersimpan.

# %%
METRIC_COLS = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
PROB_COLS = [f"p{k}" for k in range(N_CLASSES)]

def load_head(rel_path):
    ck = torch.load(os.path.join(OUT_DIR, rel_path))
    head = nn.Linear(FEAT_DIM, N_CLASSES)
    head.load_state_dict(ck["state_dict"])
    head.eval()
    return head, ck

def evaluate_all():
    met_rows, pred_frames = [], []
    for r in exp_manifest.itertuples():
        head, ck = load_head(r.checkpoint_path)
        assert ck["experiment_id"] == r.experiment_id and ck["seed"] == r.seed and ck["best_epoch"] == r.best_epoch
        for cond in TEST_CONDITIONS:
            X, Y = FEATS[f"test_{cond}"]
            with torch.no_grad():
                prob = torch.softmax(head(X), dim=1).numpy()
            y_pred = prob.argmax(1)
            y_true = Y.numpy()
            m = macro_metrics(y_true, y_pred)
            met_rows.append({"student_id": STUDENT_ID, "card_id": CARD_ID, "experiment_id": r.experiment_id,
                             "seed": r.seed, "test_condition": cond, "n_test": len(y_true), **m})
            pf = pd.DataFrame(prob, columns=PROB_COLS)
            pf.insert(0, "y_pred", y_pred)
            pf.insert(0, "y_true", y_true)
            pf.insert(0, "sample_id", te.sample_id.values)
            pf.insert(0, "test_condition", cond)
            pf.insert(0, "seed", r.seed)
            pf.insert(0, "experiment_id", r.experiment_id)
            pred_frames.append(pf)
    return pd.DataFrame(met_rows), pd.concat(pred_frames, ignore_index=True)

METRICS_PATH = os.path.join(OUT_DIR, "metrics.csv")
PRED_PATH = os.path.join(OUT_DIR, "predictions.csv")
metrics_new, preds_new = evaluate_all()

if MODE == "TRAIN":
    metrics_new.to_csv(METRICS_PATH, index=False, float_format="%.10f")
    preds_new.to_csv(PRED_PATH, index=False, float_format="%.8f")
    log("metrics.csv dan predictions.csv ditulis")
else:
    m_saved = pd.read_csv(METRICS_PATH)
    p_saved = pd.read_csv(PRED_PATH)
    ok_m = np.allclose(m_saved[METRIC_COLS].values, metrics_new[METRIC_COLS].values, atol=1e-8) and \
        (m_saved[["experiment_id", "seed", "test_condition"]].values == metrics_new[["experiment_id", "seed", "test_condition"]].values).all()
    ok_p = (p_saved.y_pred.values == preds_new.y_pred.values).all() and \
        (p_saved.sample_id.values == preds_new.sample_id.values).all() and \
        np.allclose(p_saved[PROB_COLS].values, preds_new[PROB_COLS].values, atol=1e-6)
    # Metrik dihitung ulang dari predictions.csv tersimpan (memeriksa jalur prediksi → metrik)
    ok_pm = True
    for (e, s, c), g in p_saved.groupby(["experiment_id", "seed", "test_condition"], sort=False):
        mm = macro_metrics(g.y_true.values, g.y_pred.values)
        row = m_saved[(m_saved.experiment_id == e) & (m_saved.seed == s) & (m_saved.test_condition == c)].iloc[0]
        ok_pm &= all(abs(mm[k] - row[k]) < 1e-8 for k in METRIC_COLS)
    log(f"[VERIFY] metrics match: {ok_m} | predictions match: {ok_p} | metrics-from-predictions match: {ok_pm}")
    assert ok_m and ok_p and ok_pm, "VERIFY GAGAL"
    log("[VERIFY] PASSED")

metrics = pd.read_csv(METRICS_PATH)
predictions = pd.read_csv(PRED_PATH)
assert len(metrics) == 84 and not metrics.duplicated(["experiment_id", "seed", "test_condition"]).any()
assert len(predictions) == 84 * TEST_PER_CLASS * N_CLASSES
assert set(predictions.sample_id) <= set(split_df.sample_id)
metrics.head(14)

# %% [markdown]
# ### Telusuri satu prediksi hingga masuk ke metrik (bahan video)

# %%
TRACE_SAMPLE = te.sample_id.iloc[0]
r = exp_manifest[(exp_manifest.experiment_id == FIG_EXP) & (exp_manifest.seed == FIG_SEED)].iloc[0]
head, _ = load_head(r.checkpoint_path)
pos = int(np.flatnonzero(te.sample_id.values == TRACE_SAMPLE)[0])
row_split = split_df[split_df.sample_id == TRACE_SAMPLE].iloc[0]
feat = FEATS["test_bersih"][0][pos]
with torch.no_grad():
    logits = head(feat)
prob = torch.softmax(logits, 0).numpy()
saved = predictions[(predictions.experiment_id == FIG_EXP) & (predictions.seed == FIG_SEED) &
                    (predictions.test_condition == "bersih") & (predictions.sample_id == TRACE_SAMPLE)].iloc[0]
print(f"split_manifest : {row_split.to_dict()}")
print(f"fitur cache    : test_bersih[{pos}] shape={tuple(feat.shape)}  ||f||={feat.norm():.3f}")
print(f"logits         : {np.round(logits.numpy(), 3)}")
print(f"probabilitas   : {np.round(prob, 4)}")
print(f"prediksi       : {prob.argmax()} ({CLASS_NAMES[prob.argmax()]}) | label: {row_split.class_id} ({CLASS_NAMES[row_split.class_id]})")
print(f"predictions.csv: y_pred={saved.y_pred} p={np.round(saved[PROB_COLS].values.astype(float), 4)}")
g = predictions[(predictions.experiment_id == FIG_EXP) & (predictions.seed == FIG_SEED) & (predictions.test_condition == "bersih")]
print(f"metrik dari {len(g)} baris predictions.csv: {macro_metrics(g.y_true.values, g.y_pred.values)}")
print(f"metrics.csv    : {metrics[(metrics.experiment_id == FIG_EXP) & (metrics.seed == FIG_SEED) & (metrics.test_condition == 'bersih')][METRIC_COLS].iloc[0].to_dict()}")

# %% [markdown]
# ## 10. Agregasi Hasil
# Mean ± sample standard deviation (`ddof=1`) atas 3 seed. Persen ditulis dengan dua desimal; selisih dalam *percentage points* (pp).
# ΔF1 = F1_bersih − F1_terganggu (dihitung per seed, lalu dirata-rata).

# %%
EXP_ORDER = list(EXPERIMENTS)
COND_ORDER = list(TEST_CONDITIONS)
FAMILY = {c: ("bersih" if s is None else s[0]) for c, s in TEST_CONDITIONS.items()}

def pm(mean, std, scale=100):
    return f"{scale * mean:.2f} ± {scale * std:.2f}"

g = metrics.groupby(["experiment_id", "test_condition"])[METRIC_COLS]
summary = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_std")).reset_index()
summary.to_csv(os.path.join(TAB_DIR, "summary_mean_std.csv"), index=False)

# Tabel 2: konfigurasi model dan training
table2 = pd.DataFrame([
    ("Card", CARD_ID), ("Backbone", BACKBONE), ("Pretrained weights", WEIGHTS_NAME), ("Input size", f"{INPUT_SIZE}×{INPUT_SIZE}"),
    ("Feature dim", FEAT_DIM), ("Trainable layer", f"Linear({FEAT_DIM}, 10)"), ("Training augmentation", " + ".join(CARD_AUGS)),
    ("Loss", "CrossEntropyLoss (E2/E4: 0.5·CE_clean + 0.5·CE_aug)"), ("Optimizer", OPTIMIZER_NAME), ("Learning rate", LR),
    ("Weight decay", WEIGHT_DECAY), ("Batch size (head)", BATCH_SIZE), ("Epochs", EPOCHS), ("Scheduler / early stopping", "None / None"),
    ("Checkpoint", "max val macro-F1 (clean); tie → earlier epoch"), ("Split seed", SPLIT_SEED), ("Training seeds", TRAIN_SEEDS),
    ("Shuffle generator seed", "training_seed + 1000"),
], columns=["parameter", "value"])
table2.to_csv(os.path.join(TAB_DIR, "table2_config.csv"), index=False)

# Tabel 3: hasil test bersih E1–E4
s_clean = summary[summary.test_condition == "bersih"].set_index("experiment_id").loc[EXP_ORDER]
table3 = pd.DataFrame({"experiment_id": EXP_ORDER,
                       "n_train": [EXPERIMENTS[e]["n_per_class"] * N_CLASSES for e in EXP_ORDER],
                       "augmentation": ["+".join(CARD_AUGS) if EXPERIMENTS[e]["aug"] else "none" for e in EXP_ORDER]})
for mcol in METRIC_COLS:
    table3[f"{mcol} (%)"] = [pm(s_clean.loc[e, f"{mcol}_mean"], s_clean.loc[e, f"{mcol}_std"]) for e in EXP_ORDER]
table3.to_csv(os.path.join(TAB_DIR, "table3_clean_results.csv"), index=False)

# Tabel 3b: per seed (hasil setiap seed wajib dilaporkan)
table3b = metrics[metrics.test_condition == "bersih"].pivot_table(index="experiment_id", columns="seed", values="macro_f1").loc[EXP_ORDER] * 100
table3b.round(2).to_csv(os.path.join(TAB_DIR, "table3b_clean_macro_f1_per_seed.csv"))

# Tabel 4: macro-F1 pada tujuh kondisi
s_idx = summary.set_index(["experiment_id", "test_condition"])
table4 = pd.DataFrame({c: [pm(s_idx.loc[(e, c), "macro_f1_mean"], s_idx.loc[(e, c), "macro_f1_std"]) for e in EXP_ORDER]
                       for c in COND_ORDER}, index=EXP_ORDER)
table4.index.name = "experiment_id"
table4.to_csv(os.path.join(TAB_DIR, "table4_macro_f1_conditions.csv"))

# ΔF1 per seed lalu agregasi
clean_f1 = metrics[metrics.test_condition == "bersih"].set_index(["experiment_id", "seed"]).macro_f1
delta = metrics[metrics.test_condition != "bersih"][["experiment_id", "seed", "test_condition", "macro_f1"]].copy()
delta["delta_f1"] = [clean_f1[(e, s)] - f for e, s, f in zip(delta.experiment_id, delta.seed, delta.macro_f1)]
delta.to_csv(os.path.join(TAB_DIR, "delta_f1_per_seed.csv"), index=False)
dg = delta.groupby(["experiment_id", "test_condition"]).delta_f1
delta_sum = pd.DataFrame({"mean": dg.mean(), "std": dg.std(ddof=1)}).reset_index()
table5 = pd.DataFrame({c: [pm(*delta_sum[(delta_sum.experiment_id == e) & (delta_sum.test_condition == c)][["mean", "std"]].values[0])
                           for e in EXP_ORDER] for c in CORRUPTIONS}, index=EXP_ORDER)
table5.index.name = "experiment_id (ΔF1, pp)"
table5.to_csv(os.path.join(TAB_DIR, "table5_delta_f1.csv"))

# Konsistensi arah perbedaan pada tiga seed (pertanyaan 1–4, 6)
COMPARISONS = [("E3", "E1", "data 1000 vs 250 (tanpa aug)"), ("E4", "E2", "data 1000 vs 250 (dengan aug)"),
               ("E2", "E1", "augmentasi @250"), ("E4", "E3", "augmentasi @1000")]
f1w = metrics.pivot_table(index=["test_condition", "seed"], columns="experiment_id", values="macro_f1")
cons_rows = []
for a, b, desc in COMPARISONS:
    for c in COND_ORDER:
        d = (f1w.loc[c][a] - f1w.loc[c][b]).loc[TRAIN_SEEDS].values * 100
        fam = FAMILY[c]
        cons_rows.append({"comparison": f"{a} − {b}", "meaning": desc, "test_condition": c,
                          "relation_to_card_aug": "bersih" if fam == "bersih" else ("sejenis" if fam in CARD_AUGS else "lain"),
                          **{f"seed{s}_pp": round(v, 2) for s, v in zip(TRAIN_SEEDS, d)},
                          "mean_pp": round(d.mean(), 2), "std_pp": round(d.std(ddof=1), 2),
                          "direction": "naik semua" if (d > 0).all() else ("turun semua" if (d < 0).all() else "tidak konsisten")})
consistency = pd.DataFrame(cons_rows)
consistency.to_csv(os.path.join(TAB_DIR, "table6_direction_consistency.csv"), index=False)

# Kelas yang paling sering tertukar (jumlah atas 3 seed, test bersih)
conf_rows = []
for e in EXP_ORDER:
    cm = np.zeros((N_CLASSES, N_CLASSES), dtype=int)
    for s in TRAIN_SEEDS:
        gg = predictions[(predictions.experiment_id == e) & (predictions.seed == s) & (predictions.test_condition == "bersih")]
        cm += confusion_matrix(gg.y_true, gg.y_pred, labels=list(range(N_CLASSES)))
    np.fill_diagonal(cm, 0)
    for k in np.argsort(cm, axis=None)[::-1][:5]:
        i, j = divmod(int(k), N_CLASSES)
        conf_rows.append({"experiment_id": e, "true": CLASS_NAMES[i], "pred": CLASS_NAMES[j], "count_3_seeds": int(cm[i, j])})
confused = pd.DataFrame(conf_rows)
confused.to_csv(os.path.join(TAB_DIR, "table7_top_confusions_clean.csv"), index=False)

# Distribusi prediksi dan recall per kelas (rata-rata 3 seed) — melihat apakah prediksi "menumpuk" pada kelas tertentu
pc_rows = []
for (e, cond), gg in predictions.groupby(["experiment_id", "test_condition"]):
    n_seeds = gg.seed.nunique()
    pred_counts = np.bincount(gg.y_pred, minlength=N_CLASSES) / n_seeds
    for k in range(N_CLASSES):
        is_k = gg.y_true == k
        pc_rows.append({"experiment_id": e, "test_condition": cond, "class": CLASS_NAMES[k],
                        "mean_pred_count": round(float(pred_counts[k]), 2),
                        "recall_pct": round(float(((gg.y_pred == k) & is_k).sum() / is_k.sum() * 100), 2)})
per_class = pd.DataFrame(pc_rows)
per_class.to_csv(os.path.join(TAB_DIR, "table8_per_class_pred_recall.csv"), index=False)
dom = per_class.loc[per_class.groupby(["experiment_id", "test_condition"]).mean_pred_count.idxmax()]
dom = dom.assign(top=dom["class"] + " (" + dom.mean_pred_count.map("{:.1f}".format) + ")")
print(f"Kelas yang paling sering diprediksi (rata-rata jumlah prediksi per seed dari {TEST_PER_CLASS * N_CLASSES} sampel; "
      f"seimbang = {TEST_PER_CLASS}):")
print(dom.pivot(index="experiment_id", columns="test_condition", values="top")[COND_ORDER].to_string())

try:
    from IPython.display import display
except ImportError:
    display = lambda t: print(t.to_string())
for t in (table3, table4, table5):
    display(t)
print(consistency.to_string())
print(confused.to_string())

# %% [markdown]
# ## 11. Visualisasi

# %%
COLORS = dict(zip(EXP_ORDER, ["#9ecae1", "#3182bd", "#fdae6b", "#e6550d"]))

# ΔF1 terhadap gangguan
fig, ax = plt.subplots(figsize=(9, 4))
w = 0.2
x = np.arange(len(CORRUPTIONS))
for k, e in enumerate(EXP_ORDER):
    sub = delta_sum[delta_sum.experiment_id == e].set_index("test_condition").loc[CORRUPTIONS]
    ax.bar(x + (k - 1.5) * w, sub["mean"] * 100, w, yerr=sub["std"] * 100, capsize=3, label=e, color=COLORS[e])
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(CORRUPTIONS)
ax.set_ylabel("ΔF1 = F1_bersih − F1_terganggu (pp)")
ax.set_title(f"Penurunan macro-F1 per gangguan (mean ± std, 3 seed) — {CARD_ID}")
ax.legend(ncol=4)
fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "fig_delta_f1.png"), dpi=150); plt.show()

# Macro-F1 pada tujuh kondisi
fig, ax = plt.subplots(figsize=(9, 4))
for e in EXP_ORDER:
    sub = summary[summary.experiment_id == e].set_index("test_condition").loc[COND_ORDER]
    ax.errorbar(COND_ORDER, sub.macro_f1_mean * 100, yerr=sub.macro_f1_std * 100, marker="o", capsize=3, label=e, color=COLORS[e])
ax.set_ylabel("macro-F1 (%)"); ax.set_title("Macro-F1 test pada tujuh kondisi (mean ± std, 3 seed)")
ax.legend(ncol=4); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "fig_macro_f1_conditions.png"), dpi=150); plt.show()

# Training loss dan validation macro-F1
tlog = pd.read_csv(TRAIN_LOG_PATH)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for e in EXP_ORDER:
    sub = tlog[tlog.experiment_id == e].groupby("epoch")
    for a, col in zip(axes, ["train_loss", "val_macro_f1"]):
        mu, sd = sub[col].mean(), sub[col].std(ddof=1)
        scale = 100 if col == "val_macro_f1" else 1
        a.plot(mu.index, mu * scale, label=e, color=COLORS[e])
        a.fill_between(mu.index, (mu - sd) * scale, (mu + sd) * scale, color=COLORS[e], alpha=0.2)
axes[0].set_title("Training loss (E2/E4: 0.5·CE_clean + 0.5·CE_aug)"); axes[0].set_xlabel("epoch")
axes[1].set_title("Validation macro-F1 (%) — bersih"); axes[1].set_xlabel("epoch")
for a in axes: a.legend(); a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "fig_training_curves.png"), dpi=150); plt.show()

# Confusion matrix E3 dan E4, test bersih, seed 11
fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
for a, e in zip(axes, ["E3", "E4"]):
    gg = predictions[(predictions.experiment_id == e) & (predictions.seed == 11) & (predictions.test_condition == "bersih")]
    cm = confusion_matrix(gg.y_true, gg.y_pred, labels=list(range(N_CLASSES)))
    a.imshow(cm, cmap="Blues")
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            a.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if cm[i, j] > cm.max() / 2 else "black")
    a.set_xticks(range(N_CLASSES)); a.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=8)
    a.set_yticks(range(N_CLASSES)); a.set_yticklabels(CLASS_NAMES, fontsize=8)
    a.set_xlabel("prediksi"); a.set_ylabel("label")
    a.set_title(f"{e} — test bersih, seed 11")
fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "fig_confusion_E3_E4_seed11.png"), dpi=150); plt.show()

# Dua belas sampel test pertama: bersih & terganggu, label, prediksi
pf = predictions[(predictions.experiment_id == FIG_EXP) & (predictions.seed == FIG_SEED)].set_index(["test_condition", "sample_id"])
first12 = te.head(12)
fig, axes = plt.subplots(12, len(COND_ORDER), figsize=(2.0 * len(COND_ORDER), 2.15 * 12))
for i, r in enumerate(first12.itertuples()):
    base = load_resized(r.official_split, r.original_index)
    for j, c in enumerate(COND_ORDER):
        p = pf.loc[(c, r.sample_id)]
        ok = int(p.y_pred) == r.class_id
        axes[i, j].imshow(to_img(apply_corruption(base, c)))
        header = f"[{c}]\n" if i == 0 else ""
        axes[i, j].set_title(f"{header}pred: {CLASS_NAMES[int(p.y_pred)]}", fontsize=8, color="green" if ok else "red")
        axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
    axes[i, 0].set_ylabel(f"{r.sample_id}\nlabel: {CLASS_NAMES[r.class_id]}", fontsize=8)
fig.suptitle(f"12 sampel test pertama — {FIG_EXP} seed {FIG_SEED} (hijau=benar, merah=salah)", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.985]); fig.savefig(os.path.join(FIG_DIR, "fig_first12_test.png"), dpi=120); plt.show()

# Versi ringkas (baris = kondisi, kolom = sampel) untuk laporan IEEE dua kolom
fig, axes = plt.subplots(len(COND_ORDER), 12, figsize=(12 * 1.2, len(COND_ORDER) * 1.5))
for j, r in enumerate(first12.itertuples()):
    base = load_resized(r.official_split, r.original_index)
    for i, c in enumerate(COND_ORDER):
        p = pf.loc[(c, r.sample_id)]
        ok = int(p.y_pred) == r.class_id
        a = axes[i, j]
        a.imshow(to_img(apply_corruption(base, c)))
        if i == 0:
            a.text(0.5, 1.22, f"y={CLASS_NAMES[r.class_id]}", transform=a.transAxes, ha="center", va="bottom",
                   fontsize=8, fontweight="bold", color="black")
        a.set_title(CLASS_NAMES[int(p.y_pred)], fontsize=8, color="green" if ok else "red", pad=2)
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_edgecolor("green" if ok else "red"); s.set_linewidth(1.5)
        if j == 0:
            a.set_ylabel(c, fontsize=8)
fig.suptitle(f"12 sampel test pertama — {FIG_EXP} seed {FIG_SEED}; baris atas: label (y); teks tiap citra: prediksi (hijau=benar, merah=salah)", fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.97], h_pad=0.3, w_pad=0.2)
fig.savefig(os.path.join(FIG_DIR, "fig_first12_test_compact.png"), dpi=200); plt.show()

# Maksimum enam contoh kesalahan prediksi (test bersih)
wrong = predictions[(predictions.experiment_id == FIG_EXP) & (predictions.seed == FIG_SEED) &
                    (predictions.test_condition == "bersih") & (predictions.y_true != predictions.y_pred)].head(6)
if len(wrong):
    fig, axes = plt.subplots(1, len(wrong), figsize=(2.6 * len(wrong), 3.2), squeeze=False)
    for a, r in zip(axes[0], wrong.itertuples()):
        oi = int(r.sample_id.split("_")[1])
        a.imshow(to_img(load_resized("test", oi)))
        conf = getattr(r, f"p{r.y_pred}")
        a.set_title(f"{r.sample_id}\nlabel: {CLASS_NAMES[r.y_true]}\npred: {CLASS_NAMES[r.y_pred]} ({conf:.2f})", fontsize=8)
        a.axis("off")
    fig.suptitle(f"Contoh kesalahan prediksi — {FIG_EXP} seed {FIG_SEED}, test bersih")
    fig.tight_layout(rect=[0, 0, 1, 0.86]); fig.savefig(os.path.join(FIG_DIR, "fig_misclassified.png"), dpi=150); plt.show()

# %% [markdown]
# ## 12. Pemeriksaan Artefak
# Menulis `environment.json`, `requirements.txt`, `checksums.sha256` (mode TRAIN) atau memverifikasi checksum (mode VERIFY),
# lalu menjalankan checklist final. **Simpan notebook (Ctrl+S) sebelum menjalankan sel ini** agar salinan notebook ikut di-checksum.

# %%
def sha256_file(path, buf=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(buf):
            h.update(chunk)
    return h.hexdigest()

ENV["end_time"] = now_iso()
env_path = os.path.join(OUT_DIR, "environment.json") if MODE == "TRAIN" else os.path.join(LOG_DIR, "environment_verify.json")
json.dump(ENV, open(env_path, "w"), indent=2)

if MODE == "TRAIN":
    with open(os.path.join(OUT_DIR, "requirements.txt"), "w") as f:
        f.write(f"# Python {ENV['python']} — Google Colab (free)\n")
        f.write(f"torch=={torch.__version__.split('+')[0]}\ntorchvision=={torchvision.__version__.split('+')[0]}\n")
        f.write(f"numpy=={np.__version__}\nscikit-learn=={sklearn.__version__}\npandas=={pd.__version__}\nmatplotlib=={matplotlib.__version__}\n")
    if os.path.exists(NOTEBOOK_SRC):
        shutil.copy(NOTEBOOK_SRC, os.path.join(OUT_DIR, "notebook_colab.ipynb"))
    else:
        log(f"PERINGATAN: {NOTEBOOK_SRC} tidak ditemukan; salin notebook_colab.ipynb ke OUT_DIR secara manual lalu jalankan ulang sel ini.")

def checksum_targets():
    items = []
    for rel in ["notebook_colab.ipynb", "split_manifest.csv", "experiment_manifest.csv", "metrics.csv",
                "predictions.csv", "environment.json"]:
        items.append((rel, os.path.join(OUT_DIR, rel)))
    for p in sorted(glob.glob(os.path.join(CKPT_DIR, "*.pt"))):
        items.append((os.path.relpath(p, OUT_DIR), p))
    for p in sorted(glob.glob(os.path.join(CACHE_DIR, "*", "*.npz")) + glob.glob(os.path.join(CACHE_DIR, "*", "*.json"))
                    + glob.glob(os.path.join(CACHE_DIR, "*", "aug_params.csv"))):
        items.append(("feature_cache/" + os.path.relpath(p, CACHE_DIR), p))
    return items

CHECKSUM_PATH = os.path.join(OUT_DIR, "checksums.sha256")
def write_checksums():
    lines = [f"{sha256_file(p)}  {rel}" for rel, p in checksum_targets() if os.path.exists(p)]
    open(CHECKSUM_PATH, "w").write("\n".join(lines) + "\n")
    log(f"checksums.sha256 ditulis ({len(lines)} berkas)")

if MODE == "TRAIN":
    write_checksums()
else:
    expected = dict(reversed(l.split("  ", 1)) for l in open(CHECKSUM_PATH).read().strip().splitlines())
    paths = dict(checksum_targets())
    bad = [rel for rel, h in expected.items() if rel in paths and os.path.exists(paths[rel]) and sha256_file(paths[rel]) != h]
    bad = [b for b in bad if b not in ("notebook_colab.ipynb", "progress.json") and not b.endswith("progress.json")]
    log(f"[VERIFY] checksum mismatch (selain notebook/progress): {bad if bad else 'tidak ada'}")
    assert not bad

checks = {
    "Kartu sesuai NIM (K05 untuk 13523041)": STUDENT_ID == "13523041" and CARD_ID == "K05",
    "Split == split_manifest.csv": saved_split.equals(split_df),
    "Backbone beku dan mode eval": (not backbone.training) and not any(p.requires_grad for p in backbone.parameters()),
    "12 checkpoint": len(glob.glob(os.path.join(CKPT_DIR, "E*_seed*.pt"))) == 12,
    "metrics.csv 84 baris": len(metrics) == 84,
    "predictions -> sample_id": set(predictions.sample_id) <= set(split_df.sample_id),
    "10 cache fitur": all(os.path.exists(os.path.join(CACHE_DIR, n, f"{n}.npz")) for n in CACHE_SPECS),
    "train_log.csv": os.path.exists(TRAIN_LOG_PATH),
    "environment.json": os.path.exists(os.path.join(OUT_DIR, "environment.json")),
    "checksums.sha256": os.path.exists(CHECKSUM_PATH),
    "notebook_colab.ipynb di OUT_DIR": os.path.exists(os.path.join(OUT_DIR, "notebook_colab.ipynb")),
    "README.md (isi tautan Drive + catatan AI)": os.path.exists(os.path.join(OUT_DIR, "README.md")),
    "CHANGELOG.md": os.path.exists(os.path.join(OUT_DIR, "CHANGELOG.md")),
    "report_ieee.pdf": os.path.exists(os.path.join(OUT_DIR, "report_ieee.pdf")),
}
for k, v in checks.items():
    print(("✅" if v else "❌"), k)
log(f"Checklist: {sum(checks.values())}/{len(checks)} OK | end={ENV['end_time']}")

# %% [markdown]
# ### (Opsional) Perbarui salinan notebook dan checksum
# Dipakai bila kode notebook diubah setelah run TRAIN (mis. menambah tabel/gambar) dan perubahan sudah diverifikasi
# dengan mode `VERIFY`. Sel ini hanya menyalin notebook terbaru ke `OUT_DIR` dan menghitung ulang `checksums.sha256`;
# tidak ada hasil (cache, checkpoint, metrik, prediksi) yang berubah. Catat di CHANGELOG.

# %%
REFRESH_NOTEBOOK_AND_CHECKSUMS = False
if REFRESH_NOTEBOOK_AND_CHECKSUMS:
    assert os.path.exists(NOTEBOOK_SRC), f"{NOTEBOOK_SRC} tidak ditemukan — simpan notebook di folder proyek"
    shutil.copy(NOTEBOOK_SRC, os.path.join(OUT_DIR, "notebook_colab.ipynb"))
    write_checksums()

# %% [markdown]
# ### (Opsional) Buat ZIP pengumpulan
# Jalankan setelah `README.md`, `CHANGELOG.md`, dan `report_ieee.pdf` sudah ada di `OUT_DIR`. Cache fitur **tidak** ikut ZIP.

# %%
MAKE_ZIP = False
if MAKE_ZIP:
    zip_path = os.path.join(DRIVE_ROOT, f"{STUDENT_ID}_FinalCV.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(OUT_DIR):
            for fn in files:
                p = os.path.join(root, fn)
                zf.write(p, os.path.join(f"{STUDENT_ID}_FinalCV", os.path.relpath(p, OUT_DIR)))
    print("ZIP:", zip_path, f"{os.path.getsize(zip_path) / 1e6:.1f} MB")
