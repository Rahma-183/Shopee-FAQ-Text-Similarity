"""
Modul Representasi Vektor dan Kemiripan Teks (Text Similarity).
Menyediakan wrapper untuk ekstraksi fitur TF-IDF (Unigram, Bigram) dan Word2Vec (Skip-gram),
serta perhitungan Cosine Similarity dan pencarian peringkat Top-k dokumen yang relevan.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from gensim.models import Word2Vec

class TFIDFSimilarity:
    """Model Text Similarity berbasis TF-IDF (Term Frequency - Inverse Document Frequency)."""

    def __init__(self, ngram_range=(1, 1)):
        self.ngram_range = ngram_range
        self.vectorizer = TfidfVectorizer(ngram_range=ngram_range)
        self.faq_matrix = None

    def fit(self, faq_corpus):
        """Melatih representasi vektor pada korpus FAQ dokumen target."""
        self.faq_matrix = self.vectorizer.fit_transform(faq_corpus)
        return self

    def compute_similarity(self, queries):
        """
        Menghitung matriks Cosine Similarity antara kueri pengguna dan korpus FAQ.
        Mengembalikan matriks kemiripan ukuran (N_queries, N_documents).
        """
        query_matrix = self.vectorizer.transform(queries)
        return cosine_similarity(query_matrix, self.faq_matrix)

class Word2VecSimilarity:
    """Model Text Similarity berbasis Word2Vec Word Embeddings."""

    def __init__(self, vector_size=100, window=5, min_count=1, workers=1, sg=1, epochs=30, seed=42):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.workers = workers
        self.sg = sg  # 1 untuk Skip-Gram, 0 untuk CBOW
        self.epochs = epochs
        self.seed = seed
        self.model = None
        self.faq_vectors = None

    def _get_document_vector(self, tokens):
        """Menghitung representasi vektor dokumen menggunakan rata-rata vektor kata (mean pooling)."""
        vectors = [self.model.wv[w] for w in tokens if w in self.model.wv]
        if len(vectors) > 0:
            return np.mean(vectors, axis=0)
        return np.zeros(self.vector_size)

    def fit(self, faq_corpus):
        """
        Melatih model Word2Vec Skip-gram pada korpus teks FAQ dan
        menghasilkan matriks representasi vektor dokumen.
        """
        tokenized_corpus = [doc.split() if isinstance(doc, str) else doc for doc in faq_corpus]
        self.model = Word2Vec(
            sentences=tokenized_corpus,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            workers=self.workers,
            sg=self.sg,
            epochs=self.epochs,
            seed=self.seed
        )

        faq_vectors_list = [self._get_document_vector(tokens) for tokens in tokenized_corpus]
        self.faq_vectors = np.array(faq_vectors_list)
        return self

    def compute_similarity(self, queries):
        """
        Menghitung matriks Cosine Similarity antara representasi vektor kueri dan korpus FAQ.
        Mengembalikan matriks kemiripan ukuran (N_queries, N_documents).
        """
        tokenized_queries = [q.split() if isinstance(q, str) else q for q in queries]
        query_vectors_list = [self._get_document_vector(tokens) for tokens in tokenized_queries]
        query_vectors = np.array(query_vectors_list)
        return cosine_similarity(query_vectors, self.faq_vectors)

def get_top_k_recommendations(similarity_matrix, df_faq, top_k=3):
    """
    Mengambil peringkat rekomendasi Top-k dokumen FAQ berdasarkan skor Cosine Similarity tertinggi.
    """
    top_indices = np.argsort(similarity_matrix, axis=1)[:, -top_k:][:, ::-1]
    return top_indices
