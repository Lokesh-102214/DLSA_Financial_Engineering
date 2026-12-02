"""Resilient HTTP client for NSE India archives, NSE JSON APIs, and IIMA downloads."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}


class NseHttpClient:
    """Thread-safe HTTP client with cookie warmup, retries, and polite rate limiting."""

    def __init__(
        self,
        base_url: str = "https://www.nseindia.com",
        request_delay: float = 0.35,
        timeout: int = 20,
        max_retries: int = 4,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.request_delay = request_delay
        self.timeout = timeout
        self.max_retries = max_retries
        self._local = threading.local()

    def _get_session(self) -> requests.Session:
        session = getattr(self._local, "session", None)
        if session is None:
            session = requests.Session()
            session.headers.update(DEFAULT_HEADERS)
            self._local.session = session
            self._local.cookies_warmed = False
            self._local.last_request_ts = 0.0
        return session

    def _throttle(self) -> None:
        if self.request_delay <= 0:
            return
        self._get_session()
        last_ts = getattr(self._local, "last_request_ts", 0.0)
        elapsed = time.monotonic() - last_ts
        if elapsed < self.request_delay:
            time.sleep(self.request_delay - elapsed)
        self._local.last_request_ts = time.monotonic()

    def warm_nse_cookies(self, force: bool = False) -> None:
        """Best-effort cookie warmup on NSE pages before calling JSON API endpoints."""
        session = self._get_session()
        if getattr(self._local, "cookies_warmed", False) and not force:
            return
        for warmup_path in ("/", "/companies-listing/corporate-filings-actions"):
            try:
                self._throttle()
                resp = session.get(
                    self.base_url + warmup_path,
                    headers={"Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"},
                    timeout=self.timeout,
                )
                if resp.status_code == 200:
                    break
            except requests.RequestException as exc:
                logger.debug("NSE cookie warmup request failed (%s): %s", warmup_path, exc)
        self._local.cookies_warmed = True

    def fetch_bytes(
        self,
        url: str,
        use_nse_cookies: bool = False,
        allow_404: bool = True,
    ) -> bytes | None:
        """Fetch URL bytes with exponential backoff. Returns None on 404 when allow_404=True."""
        session = self._get_session()
        if use_nse_cookies:
            self.warm_nse_cookies(force=False)

        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                self._throttle()
                resp = session.get(url, timeout=self.timeout)
                if resp.status_code == 200:
                    return resp.content
                if resp.status_code == 404 and allow_404:
                    return None
                if resp.status_code in (401, 403) and use_nse_cookies:
                    logger.warning("HTTP %s for %s; refreshing NSE cookies", resp.status_code, url)
                    self.warm_nse_cookies(force=True)
                elif resp.status_code in (429, 500, 502, 503, 504):
                    logger.warning("Transient HTTP %s for %s (attempt %d)", resp.status_code, url, attempt + 1)
                else:
                    resp.raise_for_status()
            except requests.RequestException as exc:
                last_exc = exc
                logger.warning("Request error for %s (attempt %d): %s", url, attempt + 1, exc)

            time.sleep(min(2.0 ** attempt, 16.0))

        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"Failed to fetch {url} after {self.max_retries} attempts")

    def download_to_file(
        self,
        url: str,
        dest: str | Path,
        overwrite: bool = False,
        use_nse_cookies: bool = False,
        allow_404: bool = True,
    ) -> Path | None:
        """Download URL to local path atomically. Skips download if cached and overwrite=False."""
        dest_path = Path(dest)
        if dest_path.exists() and dest_path.stat().st_size > 0 and not overwrite:
            return dest_path

        content = self.fetch_bytes(url, use_nse_cookies=use_nse_cookies, allow_404=allow_404)
        if content is None:
            return None

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
        tmp_path.write_bytes(content)
        tmp_path.replace(dest_path)
        return dest_path
