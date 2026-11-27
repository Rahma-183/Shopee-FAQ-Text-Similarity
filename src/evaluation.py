"""
Modul Evaluasi Kinerja Text Similarity & Information Retrieval.
Menyediakan perhitungan metrik evaluasi baku untuk perankingan dokumen:
1. Top-k Accuracy (Hit@k: Hit@1, Hit@3, Hit@5)
2. Mean Reciprocal Rank (MRR)
3. Classification Metrics: Accuracy, Precision (Macro), Recall (Macro), F1-Score (Macro)
4. Tabel ringkasan analisis kesalahan (Error Analysis)
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def top_k_accuracy(similarity_matrix, y_true_indices, k=1):
    """
    Menghitung proporsi kueri yang menemukan dokumen target yang benar dalam posisi peringkat k teratas (Hit@k).
    """
    top_k_preds = np.argsort(-similarity_matrix, axis=1)[:, :k]
    hits = [(y_true_indices[i] in top_k_preds[i]) for i in range(len(y_true_indices))]
    return float(np.mean(hits))

def calculate_mrr(similarity_matrix, y_true_indices):
    """
    Menghitung Mean Reciprocal Rank (MRR), yaitu rata-rata kebalikan peringkat (1/rank)
    dari dokumen jawaban yang tepat pertama kali ditemukan.
    Standar baku evaluasi Information Retrieval.
    """
    reciprocal_ranks = []
    sorted_indices = np.argsort(-similarity_matrix, axis=1)

    for i in range(len(y_true_indices)):
        target_idx = y_true_indices[i]
        matched_positions = np.where(sorted_indices[i] == target_idx)[0]
        if len(matched_positions) > 0:
            rank = matched_positions[0] + 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)

    return float(np.mean(reciprocal_ranks))

def evaluate_retrieval(similarity_matrix, y_true_indices, method_name="Model"):
    """
    Menghitung keseluruhan metrik evaluasi retrieval dan klasifikasi untuk suatu metode similarity.
    """
    y_pred_top1 = np.argsort(-similarity_matrix, axis=1)[:, 0]

    hit1 = top_k_accuracy(similarity_matrix, y_true_indices, k=1)
    hit3 = top_k_accuracy(similarity_matrix, y_true_indices, k=3)
    hit5 = top_k_accuracy(similarity_matrix, y_true_indices, k=5)
    mrr = calculate_mrr(similarity_matrix, y_true_indices)

    acc = accuracy_score(y_true_indices, y_pred_top1)
    prec = precision_score(y_true_indices, y_pred_top1, average='macro', zero_division=0)
    rec = recall_score(y_true_indices, y_pred_top1, average='macro', zero_division=0)
    f1 = f1_score(y_true_indices, y_pred_top1, average='macro', zero_division=0)

    metrics = {
        "Metode": method_name,
        "Top-1 Accuracy": hit1,
        "Top-3 Accuracy": hit3,
        "Top-5 Accuracy": hit5,
        "MRR": mrr,
        "Accuracy (Exact)": acc,
        "Precision (Macro)": prec,
        "Recall (Macro)": rec,
        "F1-Score (Macro)": f1
    }
    return metrics

def build_error_analysis_table(df_queries, y_true_indices, y_pred_indices, df_faq):
    """
    Membangun DataFrame tabel analisis pertanyaan yang diprediksi salah pada peringkat 1 (Top-1 Error).
    """
    records = []
    for i in range(len(df_queries)):
        true_idx = y_true_indices[i]
        pred_idx = y_pred_indices[i]
        is_correct = (true_idx == pred_idx)

        query_text = df_queries.iloc[i]["question"] if "question" in df_queries.columns else df_queries.iloc[i, 0]
        true_title = df_faq.iloc[true_idx]["pertanyaan faq"] if true_idx != -1 else "N/A"
        pred_title = df_faq.iloc[pred_idx]["pertanyaan faq"] if pred_idx != -1 else "N/A"

        records.append({
            "Pertanyaan Pengguna": query_text,
            "Target FAQ Asli": true_title,
            "Prediksi FAQ (Rank 1)": pred_title,
            "Status Prediksi": "Benar" if is_correct else "Salah"
        })

    return pd.DataFrame(records)
