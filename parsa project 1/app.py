"""
app.py
------
رابط کاربری Streamlit برای چت‌بات پرسش و پاسخ سایت hamhamebotik.com

اجرا:
    streamlit run app.py
"""

import os

import streamlit as st

import config
from crawler import SiteCrawler
from embedder import PageEmbedder
from embedding_utils import check_lmstudio_connection

st.set_page_config(page_title="چت‌بات هم‌همه بوتیک", page_icon="💬", layout="wide")


# ---------------------------------------------------------------------------
# توابع کمکی با کش برای جلوگیری از بارگذاری مجدد مدل‌ها در هر تعامل
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_qa_engine():
    from qa import QAEngine
    return QAEngine()


def count_saved_pages() -> int:
    if not os.path.isdir(config.PAGES_DIR):
        return 0
    return len([f for f in os.listdir(config.PAGES_DIR) if f.endswith(".json")])


def get_vector_count() -> int:
    try:
        embedder = PageEmbedder(log_callback=lambda msg: None)
        return embedder.collection_count()
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# وضعیت جلسه (Session State)
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []  # هر عضو: {"role": ..., "content": ..., "sources": [...]}

if "crawl_log" not in st.session_state:
    st.session_state.crawl_log = []

if "is_crawling" not in st.session_state:
    st.session_state.is_crawling = False


def log_message(msg: str):
    st.session_state.crawl_log.append(msg)


# ---------------------------------------------------------------------------
# نوار کناری (Sidebar)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ وضعیت سیستم")

    pages_count = count_saved_pages()
    vector_count = get_vector_count()

    col1, col2 = st.columns(2)
    col1.metric("صفحات خزیده‌شده", pages_count)
    col2.metric("تکه‌های برداری", vector_count)

    st.markdown("---")

    if st.button("🔄 شروع خزش و به‌روزرسانی بانک برداری", use_container_width=True, disabled=st.session_state.is_crawling):
        st.session_state.is_crawling = True
        st.session_state.crawl_log = []

        status_box = st.empty()
        progress_area = st.container(height=250)

        with st.spinner("در حال خزش سایت..."):
            def crawl_log_cb(msg):
                log_message(msg)
                progress_area.write(msg)

            crawler = SiteCrawler(log_callback=crawl_log_cb)
            saved_pages = crawler.crawl()

        status_box.success(f"خزش کامل شد: {len(saved_pages)} صفحه ذخیره شد.")

        with st.spinner("در حال تولید بردار (Embedding) و ذخیره در ChromaDB..."):
            def embed_log_cb(msg):
                log_message(msg)
                progress_area.write(msg)

            embedder = PageEmbedder(log_callback=embed_log_cb)
            result = embedder.process_all()

        status_box.success(
            f"برداری‌سازی کامل شد: {result['new_chunks']} تکه جدید، "
            f"{result['skipped_pages']} صفحه تکراری رد شد."
        )

        st.session_state.is_crawling = False
        get_qa_engine.clear()  # موتور QA را برای بارگذاری داده تازه، بازآوری کن
        st.rerun()

    if st.session_state.crawl_log:
        with st.expander("گزارش آخرین خزش/برداری‌سازی"):
            st.text("\n".join(st.session_state.crawl_log[-100:]))

    st.markdown("---")
    st.caption(f"سایت هدف: {config.BASE_URL}")
    st.caption(f"مدل LLM: {config.LLM_MODEL_NAME} (via LM Studio)")
    st.caption(f"آدرس LM Studio: {config.LLM_BASE_URL}")

    is_connected, status_msg = check_lmstudio_connection()
    if is_connected:
        st.success(f"LM Studio: {status_msg}")
    else:
        st.error(f"LM Studio: {status_msg}")


# ---------------------------------------------------------------------------
# بخش اصلی: رابط چت
# ---------------------------------------------------------------------------
st.title("💬 چت‌بات پاپی دالز")
st.caption("پرسش و پاسخ هوشمند درباره‌ی محتوای سایت papidolls.com")

if vector_count == 0:
    st.info("بانک اطلاعاتی هنوز خالی است. برای شروع، از نوار کناری روی «شروع خزش» بزنید.")

# نمایش تاریخچه پیام‌ها
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📎 منابع"):
                for src in msg["sources"]:
                    title = src.get("title") or src["url"]
                    st.markdown(f"- [{title}]({src['url']})")

# ورودی چت کاربر
user_question = st.chat_input("سوال خود را درباره محصولات یا محتوای سایت بپرسید...")

if user_question:
    st.session_state.messages.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):
        with st.spinner("در حال جستجو و تولید پاسخ..."):
            try:
                engine = get_qa_engine()
                result = engine.answer(user_question)
                answer_text = result["answer"]
                sources = result["sources"]
            except Exception as e:
                answer_text = f"خطا در ارتباط با سرویس مدل زبانی (LM Studio): {e}"
                sources = []

        st.markdown(answer_text)
        if sources:
            with st.expander("📎 منابع"):
                for src in sources:
                    title = src.get("title") or src["url"]
                    st.markdown(f"- [{title}]({src['url']})")

    st.session_state.messages.append(
        {"role": "assistant", "content": answer_text, "sources": sources}
    )
