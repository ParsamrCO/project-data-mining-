"""
crawler.py
----------
خزش بازگشتی تمام صفحات هم‌دامنه‌ی سایت هدف، استخراج متن اصلی و ذخیره‌ی
نتیجه به‌صورت فایل JSON در data/pages/.

اجرای مستقل:
    python crawler.py
"""

import hashlib
import json
import os
import time
import urllib.robotparser as robotparser
from collections import deque
from datetime import datetime, timezone
from urllib.parse import urljoin, urlparse, urldefrag

import requests
from bs4 import BeautifulSoup

import config


def url_to_id(url: str) -> str:
    """شناسه یکتا (md5) برای یک URL می‌سازد."""
    return hashlib.md5(url.encode("utf-8")).hexdigest()


class SiteCrawler:
    def __init__(self, base_url: str = config.BASE_URL, log_callback=None):
        self.base_url = base_url
        self.domain = urlparse(base_url).netloc
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": config.USER_AGENT})
        self.log_callback = log_callback or (lambda msg: None)

        self.robots = robotparser.RobotFileParser()
        robots_url = urljoin(base_url, "/robots.txt")
        try:
            self.robots.set_url(robots_url)
            self.robots.read()
        except Exception:
            # اگر robots.txt در دسترس نبود، فرض می‌کنیم همه چیز مجاز است
            self.robots = None

        self.visited = set()
        self.saved_pages = []

    # ------------------------------------------------------------------
    def _is_allowed(self, url: str) -> bool:
        if self.robots is None:
            return True
        try:
            return self.robots.can_fetch(config.USER_AGENT, url)
        except Exception:
            return True

    def _is_internal(self, url: str) -> bool:
        return urlparse(url).netloc == self.domain

    def _normalize(self, url: str) -> str:
        # حذف fragment (#...) و اسلش انتهایی اضافی
        url, _ = urldefrag(url)
        return url

    def _extract_links(self, soup: BeautifulSoup, current_url: str):
        links = set()
        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            if href.startswith("mailto:") or href.startswith("tel:") or href.startswith("javascript:"):
                continue
            full_url = self._normalize(urljoin(current_url, href))
            if self._is_internal(full_url):
                links.add(full_url)
        return links

    def _extract_main_text(self, soup: BeautifulSoup) -> str:
        # حذف تگ‌های غیرمتنی/نویز
        for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "svg"]):
            tag.decompose()

        # اولویت با تگ‌های معنایی رایج برای محتوای اصلی
        candidates = soup.select("main, article, [role=main], #content, .content")
        if candidates:
            text_parts = [c.get_text(separator="\n", strip=True) for c in candidates]
            text = "\n".join(text_parts)
        else:
            text = soup.get_text(separator="\n", strip=True)

        # پاکسازی خطوط خالی تکراری
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return "\n".join(lines)

    def _fetch(self, url: str):
        try:
            resp = self.session.get(url, timeout=config.REQUEST_TIMEOUT)
            resp.raise_for_status()
            content_type = resp.headers.get("Content-Type", "")
            if "text/html" not in content_type:
                return None
            return resp
        except requests.RequestException as e:
            self.log_callback(f"خطا در دریافت {url}: {e}")
            return None

    def _save_page(self, page_data: dict):
        page_id = url_to_id(page_data["url"])
        file_path = os.path.join(config.PAGES_DIR, f"{page_id}.json")
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(page_data, f, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------
    def crawl(self):
        """خزش بازگشتی (BFS) از base_url شروع می‌شود."""
        start_url = self._normalize(self.base_url)
        queue = deque([start_url])
        self.visited = set()
        self.saved_pages = []

        while queue and len(self.visited) < config.MAX_PAGES:
            url = queue.popleft()
            if url in self.visited:
                continue
            self.visited.add(url)

            if not self._is_internal(url):
                continue
            if not self._is_allowed(url):
                self.log_callback(f"رد شد (robots.txt): {url}")
                continue

            self.log_callback(f"در حال خزش: {url}")
            resp = self._fetch(url)
            time.sleep(config.CRAWL_DELAY_SECONDS)

            if resp is None:
                continue

            soup = BeautifulSoup(resp.text, "html.parser")
            title = soup.title.get_text(strip=True) if soup.title else url
            main_text = self._extract_main_text(soup)

            last_modified = resp.headers.get("Last-Modified")
            if not last_modified:
                last_modified = datetime.now(timezone.utc).isoformat()

            page_data = {
                "url": url,
                "title": title,
                "text": main_text,
                "last_modified": last_modified,
                "crawled_at": datetime.now(timezone.utc).isoformat(),
            }

            if main_text:
                self._save_page(page_data)
                self.saved_pages.append(page_data)

            for link in self._extract_links(soup, url):
                if link not in self.visited:
                    queue.append(link)

        self.log_callback(f"خزش پایان یافت. تعداد صفحات ذخیره‌شده: {len(self.saved_pages)}")
        return self.saved_pages


if __name__ == "__main__":
    crawler = SiteCrawler(log_callback=print)
    crawler.crawl()
