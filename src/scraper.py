"""
Modul Scraping FAQ Shopee Help Center.
Mengambil data kategori, subkategori, artikel, dan isi FAQ secara terstruktur melalui API resmi Help Center Shopee.
"""

import time
import csv
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

FRONTEND_ID = 4
DEVICE_ID = "da60506c-e43b-4d7a-a252-a1b5a69a2a6c"
BASE_URL = "https://help.shopee.co.id/api/inhouse/hc/mobile/v1"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; ShopeeScraper/1.0)",
    "Accept": "application/json",
}

def create_session():
    """Membuat dan mengonfigurasi session requests."""
    session = requests.Session()
    session.headers.update(HEADERS)
    return session

def get_json(session, url, params=None, max_retries=3):
    """Melakukan permintaan GET JSON dengan mekanisme percobaan ulang (retry)."""
    for i in range(max_retries):
        try:
            response = session.get(url, params=params, timeout=15)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            time.sleep(1.5)
    return None

def clean_html(html_content):
    """Membersihkan tag HTML dari konten jawaban FAQ menjadi teks polos."""
    if not html_content:
        return ""
    soup = BeautifulSoup(html_content, "html.parser")
    return soup.get_text(separator="\n").strip()

def get_all_categories(session):
    """Mengambil seluruh daftar hierarki kategori dan subkategori dari API Shopee Help Center."""
    url = f"{BASE_URL}/categories"
    data = get_json(session, url, {"frontend_id": FRONTEND_ID})
    if not data:
        return []

    categories = []

    def walk_tree(subdirs, parent=None):
        for item in subdirs:
            cat = {
                "id": item["id"],
                "name": item["category_name"],
                "parent": parent,
            }
            categories.append(cat)
            if item.get("sub_dir_info"):
                walk_tree(item["sub_dir_info"], parent=item["category_name"])

    walk_tree(data.get("dir_info", []))
    return categories

def get_articles_by_category(session, category_id):
    """Mengambil metadata artikel FAQ berdasarkan ID kategori secara berhalaman (pagination)."""
    url = f"{BASE_URL}/categories/articles"
    articles = []
    page = 1

    while True:
        params = {
            "category_id": category_id,
            "frontend_id": FRONTEND_ID,
            "page": page,
            "size": 50,
            "device_id": DEVICE_ID,
        }
        data = get_json(session, url, params)
        if not data or not data.get("articles"):
            break
        articles.extend(data["articles"])
        if len(data["articles"]) < 50:
            break
        page += 1
        time.sleep(0.2)

    return articles

def get_article_contents(session, article_ids):
    """Mengambil konten teks lengkap artikel FAQ berdasarkan kumpulan ID artikel (batch)."""
    url = f"{BASE_URL}/seo"
    params = [("frontend_id", FRONTEND_ID)] + [("article_ids", str(aid)) for aid in article_ids]
    try:
        response = session.get(url, params=params, timeout=20)
        response.raise_for_status()
        data = response.json()
        return data.get("articles", [])
    except Exception:
        return []

def scrape_shopee_faq(output_csv_path="data/raw/shopee_faq.csv"):
    """
    Menjalankan proses scraping keseluruhan untuk artikel FAQ Shopee.
    Menyimpan hasil ke dalam file CSV dengan kolom:
    [kategori, subkategori, pertanyaan faq, jawaban pertanyaan faq]
    """
    session = create_session()
    print("Mengambil daftar kategori dan subkategori Shopee...")
    categories = get_all_categories(session)
    print(f"Total kategori & subkategori terdeteksi: {len(categories)}")

    records = []

    for cat in tqdm(categories, desc="Proses Scraping Kategori"):
        cat_name = cat["parent"] or cat["name"]
        subcat_name = cat["name"] if cat["parent"] else "-"
        cat_id = cat["id"]

        articles = get_articles_by_category(session, cat_id)
        if not articles:
            continue

        ids = [str(a["id"]) for a in articles]

        # Ambil konten per batch 10 artikel untuk efisiensi
        for i in range(0, len(ids), 10):
            batch_ids = ids[i:i+10]
            contents = get_article_contents(session, batch_ids)

            for art in contents:
                title = art.get("title", "").strip()
                html = art.get("content", "")
                content_text = clean_html(html)

                if title and content_text:
                    # Filter artikel indeks agregat yang berawalan [FAQ]
                    if "[FAQ]" not in title:
                        records.append([cat_name, subcat_name, title, content_text])

            time.sleep(0.2)

    with open(output_csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["kategori", "subkategori", "pertanyaan faq", "jawaban pertanyaan faq"])
        writer.writerows(records)

    print(f"\nScraping selesai! Data disimpan di: {output_csv_path}")
    print(f"Total artikel FAQ tersimpan: {len(records)}")
    return records

if __name__ == "__main__":
    scrape_shopee_faq()
