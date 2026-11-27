"""
Modul Pra-Pemrosesan Teks (Text Preprocessing).
Menyediakan fungsi pembersihan teks, normalisasi karakter khusus, penanganan kata slang Indonesia,
normalisasi elongasi kata, serta penyesuaian istilah domain e-commerce Shopee.
"""

import re
import string
import pandas as pd

# Pemetaan normalisasi istilah spesifik e-commerce dan kata tidak baku
CUSTOM_NORMALIZATION_MAP = {
    "step": "langkah",
    "balikin": "pengembalian",
    "kalo": "kalau",
    "pesenan": "pesanan",
    "cancel": "batal",
    "minus": "berkurang",
    "failed": "gagal",
    "refund": "kembali",
    "ngaktifin": "mengaktifkan",
    "duitnya": "uangnya",
    "terus": "selalu",
    "pick": "mengambil",
    "reject": "rusak",
    "retur": "kembalikan",
    "approve": "disetujui",
    "selalu": "lalu",
    "gbisa": "gabisa",
    "lasan": "ulasan",
    "crara": "cara",
    "ngambil": "penarikan",
    "pakai": "menggunakan",
    "beli": "membeli",
    "harus": "dapat",
    "kena": "dikenakan",
    "shope": "shopee",
    "gak": "tidak",
    "ga": "tidak",
    "nggak": "tidak",
    "temen": "teman",
    "udah": "sudah",
    "dapetin": "mendapatkan",
    "pake": "pakai",
    "bikin": "buat"
}

# Stopwords manual yang dieliminasi karena bernilai informasi rendah dalam kueri
MANUAL_STOP_WORDS = set([
    'dan', 'min', 'sih', 'ku', 'aku', 'overseas', 'up'
])

# Pola regex emoji unicode
EMOJI_PATTERN = re.compile(
    "["
    u"\U0001F600-\U0001F64F"  # Emoticon
    u"\U0001F300-\U0001F5FF"  # Simbol & Piktograf
    u"\U0001F680-\U0001F6FF"  # Transportasi & Peta
    u"\U0001F1E0-\U0001F1FF"  # Bendera
    u"\U00002700-\U000027BF"  # Simbol Tambahan
    u"\U0001F900-\U0001F9FF"  # Piktograf Tambahan
    u"\U00002600-\U000026FF"  # Simbol Misc
    "]+",
    flags=re.UNICODE
)

def remove_elongation(text):
    """
    Mengatasi perpanjangan karakter berulang pada kata (contoh: 'gimaaana' -> 'gimana').
    Karakter berulang 3 kali atau lebih dikurangi menjadi 1 karakter.
    """
    return re.sub(r'(.)\1{2,}', r'\1', text)

def preprocess_faq(text):
    """
    Melakukan pra-pemrosesan pada dokumen FAQ (pertanyaan dan jawaban FAQ Shopee).
    Tahapan meliputi:
    1. Penanganan nilai kosong (missing value)
    2. Case folding (mengubah ke huruf kecil)
    3. Normalisasi karakter newline, tanda bullet, smart quotes, dan tanda baca
    4. Penghapusan angka dan emoji
    5. Penghapusan token yang terlalu pendek (<= 2 karakter)
    6. Normalisasi spasi berlebih
    """
    if pd.isna(text) or text is None:
        return ""

    text = str(text).lower()
    text = text.replace("\n", " ")
    text = re.sub(r'\b[a-z]\s*\.', ' ', text)
    text = re.sub(r'[-•→▶►▪️•·]+', ' ', text)
    text = re.sub(r"[“”‘’]", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r'\d+', ' ', text)
    text = EMOJI_PATTERN.sub(" ", text)

    # Penghapusan token pendek (<= 2 karakter) secara efisien
    words = [w for w in text.split() if len(w) > 2]
    return " ".join(words)

def preprocess_query(text):
    """
    Melakukan pra-pemrosesan pada teks pertanyaan pengguna (kueri nonformal).
    Tahapan meliputi:
    1. Penanganan nilai kosong
    2. Case folding
    3. Penghapusan karakter selain alfanumerik dan spasi
    4. Penghapusan angka
    5. Normalisasi elongasi kata
    6. Pemetaan kata slang dan istilah domain (CUSTOM_NORMALIZATION_MAP)
    7. Penghapusan stopwords manual
    8. Normalisasi spasi akhir
    """
    if pd.isna(text) or text is None:
        return ""

    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = remove_elongation(text)

    # Tokenisasi dan pemetaan normalisasi
    tokens = text.split()
    normalized_tokens = [CUSTOM_NORMALIZATION_MAP.get(t, t) for t in tokens]
    filtered_tokens = [t for t in normalized_tokens if t not in MANUAL_STOP_WORDS]

    return " ".join(filtered_tokens)
