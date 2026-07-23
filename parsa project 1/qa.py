"""
qa.py
-----
بازیابی تکه‌های مرتبط از ChromaDB بر اساس سوال کاربر، ساخت پرامپت و
دریافت پاسخ از مدل Qwen که از طریق LM Studio (فرمت سازگار با OpenAI) اجرا شده.
"""

import chromadb
from openai import OpenAI

import config
from embedding_utils import get_embedder


class QAEngine:
    def __init__(self):
        self.chroma_client = chromadb.PersistentClient(path=config.CHROMA_DIR)
        self.collection = self.chroma_client.get_or_create_collection(
            name=config.CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

        self.embedder = get_embedder()

        self.llm_client = OpenAI(
            base_url=config.LLM_BASE_URL,
            api_key=config.LLM_API_KEY,
            timeout=120.0,
            max_retries=1,
        )

    # ------------------------------------------------------------------
    def retrieve(self, question: str, top_k: int = config.RETRIEVAL_TOP_K):
        query_embedding = self.embedder.encode(question)

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
        )

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0] if "distances" in results else [None] * len(documents)

        chunks = []
        for doc, meta, dist in zip(documents, metadatas, distances):
            chunks.append({"text": doc, "url": meta.get("url"), "title": meta.get("title"), "distance": dist})
        return chunks

    def build_prompt(self, question: str, chunks: list) -> str:
        context = "\n\n".join(
            f"[منبع: {c['title'] or c['url']}]\n{c['text']}" for c in chunks
        )
        return config.PROMPT_TEMPLATE.format(context=context, question=question)

    def ask_llm(self, prompt: str) -> str:
        response = self.llm_client.chat.completions.create(
            model=config.LLM_MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=config.LLM_TEMPERATURE,
            max_tokens=config.LLM_MAX_TOKENS,
        )
        return response.choices[0].message.content

    # ------------------------------------------------------------------
    def answer(self, question: str, top_k: int = config.RETRIEVAL_TOP_K):
        """
        خط لوله کامل RAG: بازیابی -> ساخت پرامپت -> فراخوانی مدل.
        خروجی: دیکشنری شامل پاسخ متنی و لیست منابع (URL های یکتا).
        """
        chunks = self.retrieve(question, top_k=top_k)

        if not chunks:
            return {
                "answer": "متاسفانه هنوز داده‌ای در بانک اطلاعاتی وجود ندارد. لطفاً ابتدا خزش سایت را انجام دهید.",
                "sources": [],
            }

        prompt = self.build_prompt(question, chunks)
        answer_text = self.ask_llm(prompt)

        seen = set()
        sources = []
        for c in chunks:
            if c["url"] and c["url"] not in seen:
                seen.add(c["url"])
                sources.append({"url": c["url"], "title": c["title"]})

        return {"answer": answer_text, "sources": sources}
