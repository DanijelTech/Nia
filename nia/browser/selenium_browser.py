"""Selenium adapter for a locally installed Chrome or Firefox."""
from __future__ import annotations

import importlib
from typing import Any

from .policy import BrowserPolicy
from .search import SearchResult, parse_search_results, search_url


class BrowserUnavailable(RuntimeError):
    """Raised when Selenium or the requested browser is unavailable."""


class SeleniumBrowser:
    def __init__(self, policy: BrowserPolicy | None = None) -> None:
        self.policy = policy or BrowserPolicy()
        self.driver: Any | None = None

    def start(self) -> "SeleniumBrowser":
        if self.driver is not None:
            return self
        try:
            webdriver = importlib.import_module("selenium.webdriver")
        except ImportError as exc:
            raise BrowserUnavailable(
                "selenium is not installed; run pip install -e '.[browser]'"
            ) from exc
        try:
            if self.policy.engine == "chrome":
                options_module = importlib.import_module(
                    "selenium.webdriver.chrome.options")
                options = options_module.Options()
                if self.policy.headless:
                    options.add_argument("--headless=new")
                options.add_argument(
                    f"--window-size={self.policy.window_width},"
                    f"{self.policy.window_height}")
                options.add_argument("--no-first-run")
                options.add_argument("--no-default-browser-check")
                if self.policy.no_sandbox:
                    options.add_argument("--no-sandbox")
                if self.policy.disable_dev_shm:
                    options.add_argument("--disable-dev-shm-usage")
                if self.policy.binary_location:
                    options.binary_location = self.policy.binary_location
                if self.policy.profile_dir is not None:
                    options.add_argument(
                        f"--user-data-dir={self.policy.profile_dir}")
                self.driver = webdriver.Chrome(options=options)
            else:
                options_module = importlib.import_module(
                    "selenium.webdriver.firefox.options")
                options = options_module.Options()
                if self.policy.headless:
                    options.add_argument("-headless")
                if self.policy.binary_location:
                    options.binary_location = self.policy.binary_location
                if self.policy.profile_dir is not None:
                    options.add_argument("-profile")
                    options.add_argument(str(self.policy.profile_dir))
                self.driver = webdriver.Firefox(options=options)
            self.driver.set_page_load_timeout(
                self.policy.page_load_timeout_seconds)
            return self
        except Exception as exc:
            raise BrowserUnavailable(f"cannot start {self.policy.engine}: {exc}") from exc

    def open(self, url: str) -> tuple[str, str, str]:
        self.start()
        assert self.driver is not None
        self.driver.get(url)
        source = str(self.driver.page_source)
        if len(source) > self.policy.max_page_chars:
            raise BrowserUnavailable(
                f"page source exceeds max_page_chars={self.policy.max_page_chars}")
        return source, str(self.driver.title), str(self.driver.current_url)

    def search(self, query: str) -> list[SearchResult]:
        self.start()
        assert self.driver is not None
        self.driver.get(search_url(query, self.policy.search_engine))
        return parse_search_results(
            str(self.driver.page_source), self.policy.search_engine,
            self.policy.max_results_per_query)

    def close(self) -> None:
        if self.driver is not None:
            try:
                self.driver.quit()
            finally:
                self.driver = None

    def __enter__(self) -> "SeleniumBrowser":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
