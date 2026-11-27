"""
Paket Modul Analisis Kemiripan Pertanyaan Pengguna terhadap FAQ Shopee.
Menyediakan fungsionalitas ekstraksi data, pra-pemrosesan teks,
ekstraksi fitur (TF-IDF & Word2Vec), perhitungan kemiripan teks, dan metrik evaluasi.
"""

from .preprocessing import preprocess_faq, preprocess_query, CUSTOM_NORMALIZATION_MAP
from .similarity import TFIDFSimilarity, Word2VecSimilarity
from .evaluation import evaluate_retrieval, top_k_accuracy, calculate_mrr

__all__ = [
    "preprocess_faq",
    "preprocess_query",
    "CUSTOM_NORMALIZATION_MAP",
    "TFIDFSimilarity",
    "Word2VecSimilarity",
    "evaluate_retrieval",
    "top_k_accuracy",
    "calculate_mrr"
]
