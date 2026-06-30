# 🥗 Prediabeat · EDA Nutrisi Dashboard

Dashboard Streamlit untuk **Exploratory Data Analysis (EDA)** dataset nutrisi bahan pangan Indonesia
milik platform Prediabeat — mencakup 15 kolom nutrisi dan 17 kategori multihot encoding.

---

## 📌 Fitur Dashboard

| Halaman | Konten |
|---------|--------|
| 🏠 Overview | KPI, missing value chart, distribusi kategori, statistik deskriptif |
| 📊 Distribusi Nutrisi | Histogram + KDE, violin per kategori, metrics per nutrisi |
| 🔗 Korelasi & Outlier | Heatmap korelasi, boxplot multi-nutrisi, tabel outlier IQR |
| 🏷️ Kategori Spesifik | Histogram, violin, pie per 8 kategori spesifik |
| 🔖 17 Kategori Multihot | Box/violin/bar per 17 kategori multihot, tabel median |
| ⚙️ Feature Engineering | Net carbo, komposisi lemak, selisih lemak, scatter interaktif |

---

## 🖥️ Menjalankan Secara Lokal

### Prasyarat
- Python 3.11+
- pip

### Langkah-langkah

```bash
# 1. Buat folder & masuk
mkdir prediabeat-dashboard && cd prediabeat-dashboard

# 2. Salin semua file proyek ke sini:
#    dashboard.py, requirements.txt, .python-version, .streamlit/config.toml

# 3. Buat virtual environment
python -m venv venv

# Aktifkan (Mac/Linux)
source venv/bin/activate
# Aktifkan (Windows)
venv\Scripts\activate

# 4. Install dependensi
pip install -r requirements.txt

# 5. Jalankan
streamlit run dashboard.py
```

Buka browser di `http://localhost:8501`

---

## ☁️ Deploy ke Streamlit Cloud

### 1. Push ke GitHub

Pastikan struktur folder di repo adalah:
```
/
├── dashboard.py
├── requirements.txt
├── .python-version          ← PENTING: pin Python 3.11
├── README.md
└── .streamlit/
    └── config.toml
```

```bash
git init
git add .
git commit -m "Initial: Prediabeat EDA Dashboard"
git remote add origin https://github.com/<username>/prediabeat-dashboard.git
git branch -M main
git push -u origin main
```

### 2. Deploy di Streamlit Cloud

1. Buka https://share.streamlit.io
2. Login dengan GitHub
3. Klik **"New app"**
4. Isi form:
   - **Repository**: `<username>/prediabeat-dashboard`
   - **Branch**: `main`
   - **Main file path**: `dashboard.py`
5. Klik **Deploy!**

> ⚠️ File `.python-version` dengan isi `3.11` **wajib ada** agar Streamlit Cloud
> tidak menggunakan Python 3.14 yang belum kompatibel dengan beberapa library.

---

## 📦 Dependensi

```
streamlit   — web framework
pandas      — data manipulation
numpy       — komputasi numerik
plotly      — visualisasi interaktif
scipy       — KDE (gaussian_kde)
```

---

## 🗂️ Kolom Dataset

### Nutrisi (15 kolom)
`kalori_kal`, `karbohidrat_g`, `starch_g`, `serat_g`, `gula_g`, `protein_g`,
`lemak_g`, `lemak_jenuh_g`, `lemak_trans_g`, `lemak_tak_jenuh_tunggal_g (MUFA)`,
`lemak_tak_jenuh_ganda_g (PUFA)`, `sodium_mg`, `glikemik_indeks`, `zinc_mg`, `net_carbo_g`

### Kategori Spesifik (8)
`Nasi`, `Masakan`, `Lauk`, `Sayur`, `Buah`, `Snack`, `Minuman`, `Others`

### Kategori Multihot (17)
`makanan_pokok`, `lemak_minyak`, `olahan`, `lauk_nabati`, `lauk_hewani`,
`seafood`, `bumbu`, `snack`, `dessert`, `dairy`, `bahan_mentah`,
`minuman`, `buah`, `ultraproses_kemasan`, `suplemen_nutrisi`,
`bahan_olesan_tabur`, `fast_food`

---

## 🔧 Troubleshooting

| Error | Solusi |
|-------|--------|
| `ModuleNotFoundError: plotly` | Pastikan `.python-version` berisi `3.11` dan sudah di-push ke GitHub |
| `ModuleNotFoundError: scipy` | Pastikan `scipy` ada di `requirements.txt` |
| Chart tidak muncul | Hard refresh browser: `Ctrl+Shift+R` |
| Python 3.14 masih dipakai | Delete app di Streamlit Cloud → re-deploy dengan `.python-version` |

---

## 👤 Konteks Proyek

Dashboard ini bagian dari internship **MBKM di PRSDI BRIN**, Bandung — penelitian
pipeline prediksi & imputasi **Glycemic Index (GI)** makanan Indonesia untuk platform **Prediabeat**.
