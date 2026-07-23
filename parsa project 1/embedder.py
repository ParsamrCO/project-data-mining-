"""
embedder.py
-----------
خواندن صفحات ذخیره‌شده توسط crawler.py، تکه‌سازی (Chunking) متن،
تولید Embedding با sentence-transformers و ذخیره در ChromaDB.

اجرای مستقل:
    python embedder.py
"""

import hashlib
import json
import os
import time

import chromadb

try:
    # نسخه‌های جدید langchain (>=0.2) این کلاس را در پکیج جدا قرار داده‌اند
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    # سازگاری با نسخه‌های قدیمی‌تر langchain
    from langchain.text_splitter import RecursiveCharacterTextSplitter

import config
from embedding_utils import get_embedder


def url_to_id(url: str) -> str:
    return hashlib.md5(url.encode("utf-8")).hexdigest()


class PageEmbedder:
    def __init__(self, log_callback=None):
        self.log_callback = log_callback or (lambda msg: None)

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
        )

        self.log_callback(f"در حال آماده‌سازی Embedder (روش: {config.EMBEDDING_PROVIDER})...")
        self.embedder = get_embedder()

        self.client = chromadb.PersistentClient(path=config.CHROMA_DIR)
        self.collection = self.client.get_or_create_collection(
            name=config.CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    # ------------------------------------------------------------------
    def _already_processed(self, page_id: str, last_modified: str) -> bool:
        """
        بررسی می‌کند آیا این صفحه (با همین تاریخ آخرین تغییر) قبلاً
        در ChromaDB ذخیره شده تا از پردازش مجدد جلوگیری شود.
        """
        try:
            existing = self.collection.get(
                where={"$and": [{"page_id": page_id}, {"last_modified": last_modified}]},
                limit=1,
            )
            return bool(existing and existing.get("ids"))
        except Exception:
            return False

    def _remove_old_chunks(self, page_id: str):
        try:
            self.collection.delete(where={"page_id": page_id})
        except Exception:
            pass

    # ------------------------------------------------------------------
    def load_pages(self):
        pages = []
        for filename in os.listdir(config.PAGES_DIR):
            if not filename.endswith(".json"):
                continue
            file_path = os.path.join(config.PAGES_DIR, filename)
            with open(file_path, "r", encoding="utf-8") as f:
                pages.append(json.load(f))
        return pages

    def process_all(self):
        pages = self.load_pages()
        total_pages = len(pages)
        total_chunks = 0
        skipped = 0

        self.log_callback(f"تعداد کل صفحات یافت‌شده: {total_pages}")
        overall_start = time.time()

        for idx, page in enumerate(pages, start=1):
            page_id = url_to_id(page["url"])
            last_modified = page.get("last_modified", "")

            if self._already_processed(page_id, last_modified):
                skipped += 1
                self.log_callback(f"[{idx}/{total_pages}] رد شد (قبلاً پردازش شده): {page['url']}")
                continue

            # اگر نسخه قدیمی‌تری از این صفحه در بانک برداری بود، حذفش کن
            self._remove_old_chunks(page_id)

            chunks = self.splitter.split_text(page.get("text", ""))
            if not chunks:
                self.log_callback(f"[{idx}/{total_pages}] بدون متن، رد شد: {page['url']}")
                continue

            page_start = time.time()
            embeddings = self.embedder.encode(chunks)
            page_elapsed = time.time() - page_start

            ids = [f"{page_id}_{i}" for i in range(len(chunks))]
            metadatas = [
                {
                    "url": page["url"],
                    "title": page.get("title", ""),
                    "page_id": page_id,
                    "chunk_index": i,
                    "last_modified": last_modified,
                }
                for i in range(len(chunks))
            ]

            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=chunks,
                metadatas=metadatas,
            )

            total_chunks += len(chunks)
            self.log_callback(
                f"[{idx}/{total_pages}] پردازش شد: {page['url']} "
                f"({len(chunks)} تکه، {page_elapsed:.1f} ثانیه)"
            )

        overall_elapsed = time.time() - overall_start
        self.log_callback(
            f"پایان برداری‌سازی در {overall_elapsed:.1f} ثانیه. "
            f"تکه‌های جدید: {total_chunks} | صفحات رد شده (تکراری): {skipped}"
        )
        return {"new_chunks": total_chunks, "skipped_pages": skipped}

    def collection_count(self) -> int:
        try:
            return self.collection.count()
        except Exception:
            return 0


if __name__ == "__main__":
    embedder = PageEmbedder(log_callback=print)
    embedder.process_all()
