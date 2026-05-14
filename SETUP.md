# Setup & Cara Menjalankan (Offline)

## 1. Letak data

Setelah ekstrak `backtest_es.zip`, copy folder data parquet ke:

```
backtest_es/
└── data/
    └── tbbo/
        ├── 2020/05/tbbo_2020-05-13.parquet
        ├── 2020/05/tbbo_2020-05-14.parquet
        ├── 2020/06/...
        └── 2025/05/tbbo_2025-05-12.parquet
```

Struktur intinya: `data/tbbo/<YYYY>/<MM>/tbbo_<YYYY-MM-DD>.parquet` —
hierarki tahun/bulan **wajib** karena `iter_session_files()` melakukan
recursive glob `**/*.parquet`. Total ~1289 file, 2.27 GB ter-extract.

Kalau folder data-mu pakai struktur lain (misalnya semua file flat di
satu folder), kamu bisa pakai flag `--data-root /path/to/folder` saat
menjalankan `main.py` — recursive glob tetap jalan.

## 2. Install dependency

**WAJIB pakai Python 3.10, 3.11, atau 3.12** (jangan 3.13 atau 3.14 —
`numba` belum ada wheel untuk versi itu).

### Windows PowerShell (paling sering bermasalah, baca pelan-pelan)

```powershell
# Step 0 - kalau kamu lihat error "running scripts is disabled",
# jalankan SEKALI (cuma sekali per user):
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# Step 1 - cek versi Python (HARUS 3.12)
py -3.12 --version
# Kalau "py is not recognized" atau version-nya 3.13/3.14:
#   Download Python 3.12.10 dari https://www.python.org/downloads/release/python-31210/
#   Pas install centang "Add python.exe to PATH".

# Step 2 - pindah ke folder project
cd C:\Users\<user>\Downloads\backtest_es

# Step 3 - buat virtual environment pakai Python 3.12
py -3.12 -m venv .venv

# Step 4 - aktifkan venv (PowerShell pakai .ps1 BUKAN "source")
.\.venv\Scripts\Activate.ps1
# Prompt akan berubah jadi "(.venv) PS C:\...>"

# Step 5 - install dependency (jalankan baris demi baris, JANGAN pakai &&)
python -m pip install --upgrade pip
python -m pip install pandas numpy numba matplotlib scipy pytest tabulate
```

**Penting untuk PowerShell:**
- Pakai `;` (titik koma) untuk chain command, **bukan** `&&` (bash-only)
- Pakai `.\.venv\Scripts\Activate.ps1` untuk activate, **bukan** `source ...`
- Hapus venv lama yang gagal pakai `Remove-Item -Recurse -Force .venv`
- Kalau `pip install numba` gagal di Python 3.13/3.14, downgrade ke 3.12

### Linux / macOS / WSL

```bash
cd backtest_es
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install pandas numpy numba matplotlib scipy pytest tabulate
```

### Catatan numba (semua platform)

Numba dipakai untuk JIT compile loop pembentukan range bar (10x lebih
cepat dari pure Python). Pertama kali jalan akan ada warm-up ~3-5 detik
saat compile. Kalau di-skip (mis. tidak terinstall), engine fallback ke
implementasi pure-Python yang ~10x lebih lambat tapi tetap correct.

## 3. Jalankan unit tests + validation Section 10

Di PowerShell **atau** bash (sama saja, kalau venv sudah aktif):

```
python -m pytest tests/ -v
python scripts/section10_validation.py
```

24 tests harus PASS, semua entry validation Section 10 harus `OK`.

## 4. Jalankan backtest

### Quick sample (8 bulan, ~1 menit)

Linux / macOS / WSL (line continuation pakai `\`):
```bash
python main.py \
  --start 2020-05-13 --end 2020-12-31 \
  --out artifacts/sample_2020 \
  --no-robustness
```

Windows PowerShell (line continuation pakai backtick `` ` `` atau
tulis 1 baris saja):
```powershell
python main.py `
  --start 2020-05-13 --end 2020-12-31 `
  --out artifacts/sample_2020 `
  --no-robustness
```
Atau 1 baris:
```powershell
python main.py --start 2020-05-13 --end 2020-12-31 --out artifacts/sample_2020 --no-robustness
```

### Full 5-year run + robustness sweep (~60-90 menit)
```
python main.py --out artifacts/full_5y
```

### Hanya base run (tanpa robustness, ~8-10 menit):
```
python main.py --out artifacts/full_5y --no-robustness
```

### Disable OVN (jalankan sebagai RTH-only baseline):
```
python main.py --out artifacts/full_5y_rth_only --eth-data-root ""
```

### Argumen CLI selengkapnya:
```bash
python main.py --help
```

Flag yang biasa dipakai:
- `--data-root data/tbbo` (default; folder data parquet)
- `--start YYYY-MM-DD` / `--end YYYY-MM-DD` (rentang tanggal)
- `--out artifacts/run_name` (folder output report)
- `--no-robustness` (skip walk-forward + slippage + threshold sweeps)
- `--starting-equity 25000` (default = $25k EVAL)
- `--seed 42` (reproducibility untuk slippage random)

## 5. Output

Setelah selesai, folder `artifacts/<run>/` berisi:

| File | Isi |
|---|---|
| `summary.json` | Semua statistik Section 9.1-9.4 |
| `report.md` | Laporan lengkap dengan tabel & gambar |
| `trades.csv` | Detail per trade (entry/exit/scenario/P&L) |
| `per_scenario.csv` | Statistik per skenario 1-5 |
| `monthly.csv` | Statistik per bulan |
| `walk_forward.csv` | Section 9.6 walk-forward 5 periode |
| `slippage_sweep.csv` | Section 9.6 slippage sensitivity (0/dist/4-tick) |
| `delta_sweep.csv` | Section 9.6 delta threshold sensitivity |
| `acceptance_sweep.csv` | Section 9.6 acceptance threshold sensitivity |
| `equity_curve.png` | Section 9.4 equity per hari |
| `pnl_histogram.png`, `duration_histogram.png` | Section 9.5 |
| `hour_net_pnl.png`, `monthly_pnl.png` | Section 9.5 |

### Matplotlib di Windows - hal penting

Report generator pakai matplotlib dalam **non-interactive mode**.
Di `reports/report_generator.py` sudah disetel:
```python
import matplotlib
matplotlib.use("Agg")     # backend tanpa GUI, save PNG ke disk
```

Kalau kamu lihat warning:
- `UserWarning: No artists with labels found to put in legend` -> aman,
  itu cuma chart kosong di hari tanpa trade. Output tetap valid.
- `Matplotlib is building the font cache` -> normal pertama kali run,
  cuma ~5 detik.
- `RuntimeError: main thread is not in main loop` -> kamu pakai backend
  interactive (TkAgg/Qt5Agg) tapi script jalan di non-GUI thread. **Fix:**
  set `MPLBACKEND=Agg` di environment SEBELUM jalanin script:
  ```powershell
  $env:MPLBACKEND = "Agg"; python main.py ...
  ```

### Buka chart PNG

```powershell
# buka satu file PNG dengan Photos default
ii artifacts/full_5y/equity_curve.png
# atau buka semua chart sekaligus:
Get-ChildItem artifacts/full_5y/*.png | ForEach-Object { ii $_ }
```

### Buka report.md

`report.md` ada GFM-style markdown table dan inline image references.
Best viewers di Windows:
- VS Code (gratis): `code artifacts/full_5y/report.md` lalu tekan
  `Ctrl+Shift+V` untuk preview
- Typora
- Browser: convert dulu ke HTML pakai `pip install markdown && python -m markdown report.md > report.html`

## 6. OVN / ETH session data

ETH (overnight, 18:00 ET prev day -> 09:30 ET) 1-minute OHLCV sudah
ter-fetch dari Databento GLBX.MDP3 dan disimpan di:

```
data/eth/
  eth_1m_2020.parquet
  eth_1m_2021.parquet
  ...
  eth_1m_2025.parquet
```

`backtest_runner` otomatis load ini dan menghitung OVN High/Low per
RTH session, lalu menambahkan OVN High/Low (atau sweep candle's high/low
kalau sudah swept) ke active key levels.

Kalau mau **disable OVN** (re-run sebagai RTH-only):
```bash
python main.py --eth-data-root "" ...    # empty string
```
Atau set `BacktestConfig.eth_data_root = None` di code.

Kalau mau **fetch ulang** ETH data (mis. tambah hari baru) dengan API key
Databento sendiri:
```bash
export DATABENTO_API_KEY=<your_key>
python scripts/fetch_eth_data.py
```

Untuk strategi ini, 1-minute granularity sudah cukup karena OVN data
hanya dipakai untuk per-session High/Low. Spec hanya butuh tick-level
di RTH session untuk volume profile + absorption + scenarios.
