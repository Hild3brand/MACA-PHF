# MACA-PHF

**Multimodal Adaptive Cognitive Attention – Personalized Hierarchical Feedback**

MACA-PHF memperkirakan *learner state* siswa (level taksonomi Bloom, tingkat pengetahuan,
dan keterlibatan) dari **interaksi multimodal** pada tugas visualisasi data:

| Modality | Isi |
|---|---|
| `text` | jawaban/penjelasan siswa |
| `chart` / `visualization` | spesifikasi grafik Vega-Lite yang dibuat siswa |
| `behavior` | hint, revisi, waktu, klik, ganti jenis grafik, rasio idle |
| `time` | jeda antar interaksi & posisi dalam sesi |
| `context` | topik, tingkat kesulitan, jenis tugas |

Model memproses interaksi secara berurutan (*streaming*): setiap interaksi baru memperbarui
state kognitif `z_t` per sesi, dan bobot *gating* menunjukkan modality mana yang paling dipakai.

> [!NOTE]
> Seluruh data latih saat ini **sintetis** (dibangkitkan oleh `backend/data/`). Hasil prediksi
> hanya untuk demonstrasi/riset, belum divalidasi dengan data siswa asli.

---

## 1. Prasyarat

- **Python 3.10 – 3.14** ([python.org](https://www.python.org/downloads/) — di Windows centang *Add python.exe to PATH*)
- **Git** ([git-scm.com](https://git-scm.com/downloads))
- ±2 GB ruang disk (PyTorch). GPU **tidak wajib**; semua bisa jalan di CPU.

## 2. Instalasi

### Cara cepat (skrip otomatis)

```bash
git clone https://github.com/<username>/MACA-PHF.git
cd MACA-PHF
```

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
bash scripts/setup.sh
source .venv/bin/activate
```

Skrip akan membuat virtual environment `.venv`, memasang PyTorch (CPU), dependensi, dan
perintah `maca`, lalu menjalankan `maca check`. Tambahkan `-Optional` (Windows) atau
`--optional` (Linux/macOS) jika ingin memasang juga `transformers` + `mlflow`.

### Cara manual

```bash
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1      Linux/macOS: source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .                       # mendaftarkan perintah `maca`
```

> [!TIP]
> Punya GPU NVIDIA? Pasang PyTorch versi CUDA dulu sesuai petunjuk
> [pytorch.org](https://pytorch.org/get-started/locally/), lalu jalankan `pip install -r requirements.txt`.
> Skrip pelatihan otomatis memakai GPU bila tersedia.

> [!NOTE]
> Tanpa `pip install -e .` pun semua perintah tetap bisa dijalankan dengan
> `python maca.py <perintah>` dari folder root proyek.

## 3. Coba dalam 1 menit

```bash
maca check         # cek Python, dependensi, device, dan checkpoint
maca quickstart    # latih model kecil (~30 detik di CPU) + demo inferensi
maca predict       # inferensi contoh sesi memakai checkpoint bawaan
```

Contoh keluaran `maca predict`:

```
[step 0] bloom=Understand knowledge=0.206 engagement=0.862 | gating: text=0.15 visualization=0.21 behavior=0.13 time=0.27 context=0.24
[step 1] bloom=Apply      knowledge=0.393 engagement=0.927 | gating: text=0.11 visualization=0.12 behavior=0.11 time=0.62 context=0.04
[step 2] bloom=Apply      knowledge=0.376 engagement=0.933 | gating: text=0.19 visualization=0.21 behavior=0.14 time=0.37 context=0.09
```

## 4. Referensi CLI

Jalankan `maca help` atau `maca <perintah> --help` untuk opsi lengkap.

| Perintah | Fungsi |
|---|---|
| `maca check` | Cek lingkungan & checkpoint |
| `maca data [bloom\|multimodal]` | Tampilkan contoh data sintetis |
| `maca quickstart` | Latih model kecil + demo inferensi (uji instalasi) |
| `maca predict` | Inferensi lokal tanpa server |
| `maca serve` | Jalankan REST API (FastAPI) |
| `maca train` | Latih MACA-PHF (preset `m3-*` / `m4-*`) |
| `maca baseline` | Latih baseline teks `a0` (BoW-MLP), `a1` (Transformer), `a2` (XLM-R) |
| `maca basic` | Latih BoW-MLP / Transformer dasar pada teks Bloom |
| `maca roberta` | Latih XLM-RoBERTa (butuh `requirements-optional.txt`, unduh ±1 GB) |
| `maca experiment` | Jalankan banyak preset × seed sekaligus |
| `maca ablation` | Uji statistik (Wilcoxon + Holm, Friedman) dari CSV hasil |

### Prediksi (`maca predict`)

```bash
# file JSON berisi beberapa interaksi dalam satu sesi (lihat examples/sample_session.json)
maca predict -f examples/sample_session.json

# satu interaksi cepat dari teks
maca predict -t "Saya menyimpulkan penjualan naik karena April tertinggi" --mark line --title "Tren"

# keluaran JSON mentah, checkpoint lain
maca predict --json --checkpoint checkpoints/quickstart.pt
```

Format file: satu objek interaksi, daftar interaksi, atau `{"session_id": ..., "interactions": [...]}`.
Setiap interaksi wajib punya `text` dan `visualization` (Vega-Lite); `behavior` dan `context` opsional.

### Pelatihan (`maca train`)

```bash
maca train --preset m4-3 --scenario cue --aux_affect 1.0 --epochs 20 --save checkpoints/model_saya.pt
maca train --preset m3-7 --seed 1 --csv results/hasil_saya.csv
```

| Preset | Modality | Fusion | CATT | Gate |
|---|---|---|---|---|
| `m3-0` | text | static | – | – |
| `m3-1` | text, chart | static | – | – |
| `m3-2` | text, chart, behavior | static | – | – |
| `m3-3` | semua | static | – | – |
| `m3-4` | semua | MCF | – | – |
| `m3-5` / `m3-6` / `m3-7` | semua | MCF | time / cog / both | – |
| `m4-1` | semua | MCF | – | uniform (kontrol) |
| `m4-2` | semua | MCF | – | input |
| `m4-3` | semua | MCF | – | state `[h_t ‖ z_{t-1}]` |
| `m4-4` | semua | MCF | – | oracle (diagnostik saja) |

Hanya model *gated* (`m4-*`, kecuali `m4-4`) yang bisa disimpan dengan `--save` dan dilayani lewat API.

### Eksperimen & ablation

```bash
maca experiment --presets m3-3,m3-7,m4-3 --seeds 1,2,3,4,5 --scenario base --csv results/exp.csv
maca ablation --csv results/exp.csv --scenario base --configs m3-3,m3-7,m4-3 --pairs m3-3:m3-7,m3-7:m4-3
```

Hasil eksperimen penulis tersedia di folder [`results/`](results/) (`m3_results.csv`, `m4_results.csv`, `m4b_results.csv`).

## 5. REST API

```bash
maca serve                     # http://127.0.0.1:8000  — dokumentasi interaktif di /docs
maca serve --host 0.0.0.0 --port 8080 --checkpoint checkpoints/quickstart.pt
```

| Method | Endpoint | Fungsi |
|---|---|---|
| `GET` | `/health` | status & konfigurasi checkpoint |
| `POST` | `/learner-state` | kirim satu interaksi, dapat state terbaru sesi |
| `DELETE` | `/sessions/{session_id}` | reset state sesi |

Contoh request (`examples/api_request.json`):

```bash
# Linux/macOS/Git Bash
curl -X POST http://127.0.0.1:8000/learner-state -H "Content-Type: application/json" -d @examples/api_request.json
```
```powershell
# Windows PowerShell
Invoke-RestMethod -Uri http://127.0.0.1:8000/learner-state -Method Post -ContentType "application/json" -InFile examples\api_request.json
```

Contoh respons:

```json
{
  "session_id": "demo-api",
  "interaction_id": "i0",
  "cognitive_state": {"knowledge": 0.4331, "engagement": 0.7942, "cognitive_load": null, "competence": null},
  "gating": {"text": 0.1002, "visualization": 0.2137, "behavior": 0.0755, "time": 0.485, "context": 0.1256},
  "meta": {"step_index": 0, "bloom": "Apply", "gate_mode": "state", "trained_on": "synthetic", "scenario": "cue"}
}
```

Kirim `interaction_id` yang sama dua kali tidak memajukan state (idempoten). Checkpoint default
bisa diganti lewat variabel lingkungan `MACA_CHECKPOINT`.

## 6. Struktur proyek

```
MACA-PHF/
├── maca.py                    # shortcut: python maca.py <perintah>
├── pyproject.toml             # paket + entry point `maca`
├── requirements*.txt
├── scripts/setup.ps1|sh       # setup otomatis
├── examples/                  # contoh input predict & API
├── checkpoints/maca_m4.pt     # checkpoint bawaan (m4-3, cue, aux_affect=1.0)
├── results/                   # CSV hasil eksperimen
└── backend/
    ├── cli.py                 # implementasi CLI
    ├── api/main.py            # FastAPI
    ├── inference/service.py   # inferensi streaming per sesi
    ├── data/                  # generator data sintetis, tokenizer, dataset
    ├── models/
    │   ├── maca_phf/          # encoder, MCF, CATT, gating, PHF, model utama
    │   ├── basic_transformer/ # Transformer dari nol (baseline a1)
    │   ├── baselines/         # BoW-MLP (baseline a0)
    │   └── pretrained/        # XLM-RoBERTa (baseline a2)
    ├── training/              # skrip pelatihan
    └── evaluation/            # metrik & uji statistik ablation
```

## 7. Troubleshooting

| Masalah | Solusi |
|---|---|
| `maca` tidak dikenali | Aktifkan venv dulu, atau jalankan `python maca.py ...` |
| `running scripts is disabled` (PowerShell) | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `ModuleNotFoundError: backend` | Jalankan dari folder root proyek atau `pip install -e .` |
| `ModuleNotFoundError: transformers` | Hanya perlu untuk `roberta` / baseline `a2`: `pip install -r requirements-optional.txt` |
| `checkpoint 'oracle' hanya diagnostik` | Simpan checkpoint dari preset `m4-1/2/3`, bukan `m4-4` |
| Port 8000 terpakai | `maca serve --port 8080` |
| Pelatihan lambat di CPU | Kurangi `--n_sessions` / `--epochs`, atau gunakan GPU / Google Colab |
