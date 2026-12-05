"""Policy for local browser automation with Chrome or Firefox."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BrowserPolicy:
    engine: str = "chrome"
    headless: bool = True
    binary_location: str | None = None
    profile_dir: Path | None = None
    use_existing_profile: bool = False
    page_load_timeout_seconds: float = 30.0
    max_pages: int = 20
    max_depth: int = 1
    max_page_chars: int = 5_000_000
    max_results_per_query: int = 10
    search_engine: str = "bing"
    same_site_only: bool = True
    no_sandbox: bool = False
    disable_dev_shm: bool = False
    window_width: int = 1280
    window_height: int = 900

    VALID_ENGINES = frozenset({"chrome", "firefox"})
    VALID_SEARCH = frozenset({"duckduckgo", "bing", "google"})

    def __post_init__(self) -> None:
        if self.engine not in self.VALID_ENGINES:
            raise ValueError(f"unknown browser engine {self.engine!r}")
        if self.search_engine not in self.VALID_SEARCH:
            raise ValueError(f"unknown search engine {self.search_engine!r}")
        if self.page_load_timeout_seconds <= 0.0:
            raise ValueError("page_load_timeout_seconds must be positive")
        for name in ("max_pages", "max_page_chars", "max_results_per_query",
                     "window_width", "window_height"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.max_depth < 0:
            raise ValueError("max_depth must be non-negative")
        if self.use_existing_profile and self.profile_dir is None:
            raise ValueError(
                "use_existing_profile requires an explicit profile_dir")
