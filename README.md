# Analisis Kemiripan Pertanyaan Pengguna Terhadap FAQ Shopee Menggunakan Metode Text Similarity

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![NLP](https://img.shields.io/badge/Task-Text%20Similarity%20%7C%20FAQ%20Retrieval-orange)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.5%2B-F7931E?logo=scikit-learn)
![Gensim](https://img.shields.io/badge/Gensim-4.3%2B-green)
![Status](https://img.shields.io/badge/Status-Completed-success)

Proyek ini menyajikan analisis komparatif performa metode *Text Similarity* dalam memetakan pertanyaan pengguna (*user queries*) berbahasa nonformal/sehari-hari ke artikel *Frequently Asked Questions* (FAQ) resmi pada platform *e-commerce* Shopee Indonesia.

---

## Daftar Isi
- [Latar Belakang](#latar-belakang)
- [Tujuan Penelitian](#tujuan-penelitian)
- [Struktur Repositori](#struktur-repositori)
- [Dataset](#dataset)
- [Alur Metodologi](#alur-metodologi)
- [Eksperimen & Hasil Evaluasi](#eksperimen--hasil-evaluasi)
- [Pembahasan & Analisis Temuan](#pembahasan--analisis-temuan)
- [Panduan Instalasi & Penggunaan](#panduan-instalasi--penggunaan)
- [Laporan Proyek](#laporan-proyek)

---

## Latar Belakang

Layanan bantuan mandiri (*self-service*) berbasis FAQ memegang peranan krusial dalam operasional *e-commerce* skala besar seperti Shopee. Namun, dalam praktiknya sering timbul kendala **kesenjangan linguistik (*vocabulary mismatch*)**:
- **Pertanyaan Pengguna:** Cenderung menggunakan bahasa percakapan santai, kata slang, singkatan, serta variasi penulisan tidak baku (contoh: *"gimana cara balikin dana tiket bioskop?"*, *"kok aku gabisa bayar pake COD sih"*).
- **Artikel FAQ Resmi:** Ditulis menggunakan bahasa Indonesia formal, terstruktur, serta sarat akan istilah teknis dan nama fitur resmi (contoh: *"[Tiket Bioskop] Bagaimana cara mengajukan pengembalian dana Tiket Bioskop?"*, *"[Bayar di Tempat] Mengapa saya tidak bisa membayar menggunakan metode pembayaran COD (Bayar di Tempat)?"*).

Kesenjangan ini kerap mengakibatkan pengguna kesulitan menemukan artikel solusi yang tepat, sehingga meningkatkan beban tiket pada tim *customer service*. Proyek ini mengevaluasi seberapa efektif teknik representasi fitur berbasis frekuensi leksikal (*TF-IDF*) dan semantik (*Word2Vec*) dalam mengatasi tantangan tersebut ketika dipadukan dengan metrik *Cosine Similarity*.

---

## Tujuan Penelitian

1. Menganalisis tingkat kemiripan semantik dan leksikal antara pertanyaan pengguna dan korpus FAQ Shopee.
2. Membandingkan performa tiga teknik *feature engineering*:
   - **TF-IDF Unigram (1-gram)**
   - **TF-IDF Bigram (2-gram)**
   - **Word2Vec (Skip-Gram Embeddings)**
3. Mengevaluasi akurasi perankingan sistem menggunakan metrik standar *Information Retrieval* (*Top-k Accuracy* / *Hit@k* dan *Mean Reciprocal Rank* / *MRR*) serta metrik klasifikasi formal.

---

## Struktur Repositori

Repositori ini disusun secara modular dan terstruktur sesuai standar dokumentasi proyek data science dan machine learning:

```
├── README.md                          # Dokumentasi utama proyek
├── requirements.txt                   # Daftar dependensi pustaka Python
├── .gitignore                         # File pengabaian Git standar Python & cache
├── data/
│   └── raw/
│       ├── shopee_faq.csv             # 1.148 artikel FAQ hasil scraping Help Center Shopee
│       ├── pertanyaan_pengguna.csv    # 50 sampel kueri pengguna bahasa nonformal
│       └── pertanyaan_pengguna_dan_kj.csv # Data evaluasi kueri beserta ground truth FAQ
├── notebooks/
│   └── analisis_kemiripan_faq_shopee.ipynb # Notebook analisis utama lengkap dengan output & visualisasi
├── src/                               # Modul kode sumber terstruktur
│   ├── __init__.py                    # Inisialisasi paket modul src
│   ├── scraper.py                     # Skrip web scraping API Shopee Help Center
│   ├── preprocessing.py               # Modul pembersihan teks, normalisasi slang & domain
│   ├── similarity.py                  # Modul ekstraksi fitur dan komputasi Cosine Similarity
│   └── evaluation.py                  # Modul perhitungan metrik (Top-k, MRR, Macro F1)
└── docs/
    └── Laporan Final Project PT Kelompok 16.pdf # Laporan akademis lengkap (46 halaman)
```

---

## Dataset

Proyek ini menggunakan dua korpus data utama:

1. **Korpus FAQ Shopee (Dokumen Target):**
   - Dikumpulkan langsung dari API publik Shopee Help Center Indonesia (`help.shopee.co.id`).
   - Mencakup **1.148 artikel FAQ** unik yang terbagi dalam 51 kategori dan subkategori (seperti Belanja, Pembayaran, Pengiriman, Mitra Pengemudi, dan Akun).
   - Setiap entri memuat kategori, subkategori, judul pertanyaan FAQ, dan teks lengkap isi solusi.
   - Panjang rata-rata dokumen: **298 kata** per artikel.

2. **Korpus Pertanyaan Pengguna (Data Uji):**
   - Terdiri dari **50 pertanyaan realistis** yang mensimulasikan kueri asli pengguna dengan gaya bahasa santai, slang, dan singkatan.
   - Dilengkapi *ground truth* berupa tautan ke judul artikel FAQ resmi yang menjadi jawaban definitif.
   - Panjang rata-rata kueri: **9 kata** per kueri.

---

## Alur Metodologi

Tahapan pelaksanaan proyek mengikuti alur kerja pemrosesan teks yang sistematis:

```
┌─────────────────────────────────┐
│   Akuisisi Data (Web Scraping)  │
│ API Shopee Help Center (JSON)   │
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│       Text Preprocessing        │
│  - Case Folding & Cleaning      │
│  - Normalisasi Slang & Domain   │
│  - Reduksi Noise & Stopwords    │
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│       Feature Engineering       │
│  1. TF-IDF Unigram (1-gram)     │
│  2. TF-IDF Bigram (2-gram)      │
│  3. Word2Vec (Skip-Gram, d=100) │
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│    Perhitungan Kemiripan Teks   │
│        Cosine Similarity        │
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│     Evaluasi & Visualisasi      │
│  - Top-k Accuracy (Hit@1, 3, 5) │
│  - Mean Reciprocal Rank (MRR)   │
│  - Confusion Matrix & t-SNE     │
└─────────────────────────────────┘
```

### Detail Tahapan:
1. **Pra-Pemrosesan Teks (*Text Preprocessing*):**
   - *Dokumen FAQ:* Pembersihan tag HTML, tanda baca, angka, bullet points, emoji unicode, dan token sangat pendek ($\le 2$ karakter).
   - *Kueri Pengguna:* Penanganan pemanjangan kata (*elongation reduction*), pemetaan kata slang dan istilah *e-commerce* melalui kamus normalisasi terpadu (contoh: *balikin* $\rightarrow$ *pengembalian*, *pesenan* $\rightarrow$ *pesanan*, *cancel* $\rightarrow$ *batal*, *ngaktifin* $\rightarrow$ *mengaktifkan*), serta eliminasi *stopwords* manual.
2. **Ekstraksi Fitur (*Feature Engineering*):**
   - **TF-IDF Unigram:** Menghitung frekuensi kata tunggal dengan pembobotan invers frekuensi dokumen.
   - **TF-IDF Bigram:** Menangkap frasa dua kata berurutan (`ngram_range=(2, 2)`).
   - **Word2Vec Skip-Gram:** Pelatihan arsitektur Skip-gram (`vector_size=100`, `window=5`, `epochs=30`, `seed=42`) dengan agregasi dokumen menggunakan *mean vector pooling*.
3. **Perhitungan Kemiripan (*Similarity Calculation*):**
   Menggunakan *Cosine Similarity* untuk mengukur derajat keselarasan sudut antarvektor kueri dan dokumen target:
   $$\text{Cosine Similarity}(\vec{q}, \vec{d}) = \frac{\vec{q} \cdot \vec{d}}{\|\vec{q}\| \|\vec{d}\|}$$

---

## Eksperimen & Hasil Evaluasi

Pengujian dilakukan terhadap 50 kueri pengguna dengan membandingkan peringkat rekomendasi artikel terhadap *ground truth*.

### Tabel Perbandingan Metrik Kinerja (Baseline: Judul + Isi Jawaban)

| Metode Representasi Teks | Top-1 Accuracy (Hit@1) | Top-3 Accuracy (Hit@3) | Top-5 Accuracy (Hit@5) | MRR (Mean Reciprocal Rank) | Precision (Macro) | Recall (Macro) | F1-Score (Macro) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF Unigram** | **40.00%** | **72.00%** | **80.00%** | **0.5816** | **0.2585** | **0.2754** | **0.2633** |
| **Word2Vec (Skip-Gram)** | **34.00%** | **62.00%** | **68.00%** | **0.5104** | **0.2111** | **0.2267** | **0.2156** |
| **TF-IDF Bigram** | **32.00%** | **54.00%** | **60.00%** | **0.4527** | **0.1959** | **0.2027** | **0.1982** |

> **Catatan Metrik:** Korpus dokumen memiliki 1.148 kelas FAQ dengan 50 kueri pengujian. Pada kondisi kelas berjumlah besar dengan sampel terbatas, metrik *macro-average* terdistribusi di seluruh kelas yang mayoritas bernilai nol (*zero-support*). Oleh karena itu, metrik penelusuran standar industri (**Top-k Accuracy / Hit@k** dan **MRR**) menjadi tolok ukur utama yang paling representatif.

### Studi Ablasi: Analisis Representasi Field (Baseline vs Optimasi Field)

Pada konfigurasi *baseline*, kueri pengguna yang singkat (rata-rata 9 kata) dicocokkan terhadap gabungan judul dan seluruh isi jawaban FAQ (rata-rata 298 kata). Untuk menguji pengaruh panjang dokumen (*term frequency dilution* dan *centroid drift*) tanpa mengubah algoritma dasar, dilakukan studi ablasi dengan membandingkan pembobotan judul dan pencocokan langsung ke judul FAQ (*Question-to-Title Matching*):

| Konfigurasi Representasi Target | Metode | Top-1 Accuracy (Hit@1) | Top-3 Accuracy (Hit@3) | Top-5 Accuracy (Hit@5) | MRR |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Baseline** *(Judul + Isi)* | TF-IDF Unigram (1, 1) | 40.00% | 72.00% | 80.00% | 0.5816 |
| **Weighted Field** *(3x Judul + Isi)* | TF-IDF Unigram (1, 1) | 56.00% | 80.00% | 86.00% | 0.6957 |
| **Title Only** *(Hanya Judul FAQ)* | TF-IDF Unigram (1, 1) | 64.00% | 84.00% | 94.00% | 0.7619 |
| **Title Only** *(Hanya Judul FAQ)* | **TF-IDF Unigram + Bigram (1, 2)** | **66.00%** | **88.00%** | **94.00%** | **0.7816** |
| **Baseline** *(Judul + Isi)* | TF-IDF Bigram (2, 2) | 32.00% | 54.00% | 60.00% | 0.4527 |
| **Title Only** *(Hanya Judul FAQ)* | TF-IDF Bigram (2, 2) | 44.00% | 64.00% | 68.00% | 0.5488 |
| **Baseline** *(Judul + Isi)* | Word2Vec (Skip-Gram) | 34.00% | 62.00% | 68.00% | 0.5104 |
| **Title Only** *(Hanya Judul FAQ)* | Word2Vec (Skip-Gram) | 42.00% | 62.00% | 70.00% | 0.5461 |

---

## Pembahasan & Analisis Temuan

1. **Keunggulan TF-IDF Unigram pada FAQ Domain-Spesifik:**
   - Pada skenario *baseline*, TF-IDF Unigram mencatatkan performa terbaik dengan **Top-3 Accuracy 72.00%**, **Top-5 Accuracy 80.00%**, dan **MRR 0.5816**.
   - Keberhasilan ini didorong oleh komponen *Inverse Document Frequency* (IDF) yang memberikan bobot tinggi pada kata kunci unik seperti *"seabank"*, *"shopeepay"*, *"bioskop"*, *"spaylater"*, dan *"mitra"*. Begitu kata kunci spesifik ini terdeteksi pada kueri, model langsung memprioritaskan dokumen terkait secara presisi.

2. **Keterbatasan TF-IDF Bigram Murni Akibat Kelangkaan Matriks (*High Sparsity*):**
   - Matriks TF-IDF Bigram memiliki tingkat kelangkaan ekstrem mencapai **99.94%**.
   - Meskipun mampu mempertahankan urutan frasa, gaya penulisan pengguna yang fleksibel dan santai sering kali tidak memuat kombinasi dua kata yang persis sama dengan redaksi artikel formal, sehingga banyak pasangan kata pada kueri tidak menemukan padanan di korpus target (*zero-match*).

3. **Perilaku Semantik Word2Vec dan Fenomena *Centroid Drift*:**
   - Word2Vec Skip-gram yang dikonfigurasi dengan tepat (`sg=1`, `epochs=30`, `seed=42`) mencapai **Top-1 Accuracy 34.00%** dan **MRR 0.5104** pada *baseline*, serta meningkat menjadi **Top-1 Accuracy 42.00%** dan **MRR 0.5461** pada skenario *Title Only*.
   - Penerapan *mean vector pooling* (merata-ratakan vektor seluruh kata dalam dokumen) pada artikel FAQ yang panjang menimbulkan pergeseran pusat vektor (*centroid drift*). Kata kunci inti mengalami pelarutan (*dilution*) oleh ratusan kata penjelas umum lainnya dalam artikel.

4. **Dampak Keselarasan Struktur Field (Hasil Studi Ablasi):**
   - Penyelarasan pencocokan kueri ke **Judul FAQ (*Title Only*)** meningkatkan performa seluruh metode secara konsisten tanpa menambah algoritma baru. Pada TF-IDF Unigram, Top-1 Accuracy meningkat sebesar **+24%** (dari 40.00% menjadi 64.00%) dan Top-5 mencapai **94.00%**.
   - Kombinasi TF-IDF Unigram + Bigram `(1, 2)` pada judul FAQ menghasilkan performa tertinggi (**Top-1 Accuracy 66.00%**, **Top-3 Accuracy 88.00%**, dan **MRR 0.7816**), yang berarti hampir 9 dari 10 pertanyaan pengguna langsung menemukan artikel yang tepat pada 3 rekomendasi teratas.

5. **Implikasi Arsitektur Sistem Produksi:**
   - Untuk skenario *FAQ Retrieval* berbasis kueri pendek ke dokumen panjang, pendekatan *sparse lexical retrieval* berbasis pembobotan *field* (memprioritaskan judul artikel) terbukti tangguh, efisien, dan hemat sumber daya komputasi.
   - Rekomendasi pengembangan sistem ke tahap produksi adalah menerapkan **Hybrid Search** (mengombinasikan skor leksikal TF-IDF/BM25 dengan skor *dense semantic retrieval*) serta pembobotan terpisah (*field-specific weighting*) antara judul FAQ dan isi jawaban FAQ.

---

## Panduan Instalasi & Penggunaan

### 1. Prasyarat Sistem
- Python versi 3.10 atau yang lebih baru
- Lingkungan virtual (*recommended*)

### 2. Klonasi Repositori & Instalasi Dependensi
```bash
# Klonasi repositori
git clone https://github.com/myberryy/PROJEK-UAS-PEMTROSESAN-TEKS-KEL-16.git
cd PROJEK-UAS-PEMTROSESAN-TEKS-KEL-16

# Buat dan aktifkan virtual environment (opsional namun disarankan)
python -m venv venv
# Untuk Windows:
venv\Scripts\activate
# Untuk macOS/Linux:
source venv/bin/activate

# Instalasi dependensi
pip install -r requirements.txt
```

### 3. Menjalankan Notebook Eksperimen
Jalankan Jupyter Notebook untuk mengeksplorasi kode, visualisasi interaktif, dan tabel evaluasi lengkap:
```bash
jupyter notebook notebooks/analisis_kemiripan_faq_shopee.ipynb
```

### 4. Menggunakan Modul Python Terstruktur
Fungsi-fungsi dalam repositori dapat diimpor langsung dalam skrip Python:
```python
from src.preprocessing import preprocess_faq, preprocess_query
from src.similarity import TFIDFSimilarity
from src.evaluation import top_k_accuracy

# Inisialisasi dan pelatihan model TF-IDF
model = TFIDFSimilarity(ngram_range=(1, 1))
model.fit(corpus_faq)

# Hitung matriks kemiripan untuk kueri pengguna
sim_matrix = model.compute_similarity(queries_bersih)
```

---