"""
embedding_utils.py
-------------------
لایه‌ی مشترک تولید Embedding که هم توسط embedder.py و هم qa.py استفاده می‌شود
تا سوال کاربر و متن صفحات همیشه با یک مدل و روش یکسان برداری شوند
(در غیر این صورت شباهت کسینوسی معنادار نخواهد بود).

دو حالت پشتیبانی می‌شود (با config.EMBEDDING_PROVIDER کنترل می‌شود):
  - "lmstudio": از endpoint استاندارد /v1/embeddings در LM Studio استفاده می‌کند.
  - "local":    از کتابخانه sentence-transformers روی سیستم خودتان استفاده می‌کند.
"""

from openai import OpenAI

import config


class LMStudioEmbedder:
    """تولید Embedding با فراخوانی مدل embedding بارگذاری‌شده در LM Studio."""

    def __init__(self):
        self.client = OpenAI(
            base_url=config.LLM_BASE_URL,
            api_key=config.LLM_API_KEY,
            timeout=60.0,      # حداکثر ۶۰ ثانیه صبر برای هر درخواست (نه ۶۰۰ ثانیه پیش‌فرض)
            max_retries=1,     # فقط یک بار تلاش مجدد در صورت خطای موقت
        )
        self.model_name = config.EMBEDDING_MODEL_NAME

    def encode(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        response = self.client.embeddings.create(model=self.model_name, input=texts)
        # ترتیب خروجی با ترتیب ورودی یکی است
        return [item.embedding for item in response.data]


class LocalEmbedder:
    """تولید Embedding با sentence-transformers روی سیستم محلی."""

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(config.LOCAL_EMBEDDING_MODEL_NAME, device=config.EMBEDDING_DEVICE)

    def encode(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        return self.model.encode(texts, show_progress_bar=False).tolist()


def get_embedder():
    """بر اساس config.EMBEDDING_PROVIDER، شیء embedder مناسب را برمی‌گرداند."""
    if config.EMBEDDING_PROVIDER == "lmstudio":
        return LMStudioEmbedder()
    elif config.EMBEDDING_PROVIDER == "local":
        return LocalEmbedder()
    else:
        raise ValueError(
            f"مقدار نامعتبر برای EMBEDDING_PROVIDER: {config.EMBEDDING_PROVIDER!r} "
            "(باید 'lmstudio' یا 'local' باشد)"
        )


def check_lmstudio_connection():
    """
    بررسی سریع می‌کند که سرور LM Studio روی config.LM_STUDIO_BASE_URL در دسترس است یا نه.
    برای نمایش وضعیت در نوار کناری Streamlit استفاده می‌شود، نه برای جریان اصلی برنامه.
    خروجی: (is_connected: bool, message: str)
    """
    import requests

    base = config.LM_STUDIO_BASE_URL.rstrip("/")
    # اکثر سرورهای سازگار با OpenAI (از جمله LM Studio) لیست مدل‌ها را در این مسیر می‌دهند
    models_url = f"{base}/models"

    try:
        resp = requests.get(models_url, timeout=5)
        if resp.status_code == 200:
            return True, "متصل ✅"
        return False, f"پاسخ غیرمنتظره از سرور (کد {resp.status_code})"
    except requests.exceptions.ConnectionError:
        return False, f"عدم دسترسی به {config.LM_STUDIO_BASE_URL} — LM Studio روشن نیست یا آدرس اشتباه است"
    except requests.exceptions.Timeout:
        return False, "زمان اتصال به پایان رسید (Timeout)"
    except Exception as e:
        return False, f"خطای نامشخص: {e}"
