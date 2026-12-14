from functools import lru_cache
from typing import Any
import logging

import yaml, re, os
from dotenv import load_dotenv
from pathlib import Path


# ---------- paths ----------
SRC_DIR = Path(__file__).resolve().parents[1]   # .../project/src
ROOT_DIR = SRC_DIR.parent                       # .../project
LOG_DIR = SRC_DIR / "logs"

load_dotenv(ROOT_DIR / ".env")

# ---------- config ----------
_ENV_PATTERN = re.compile(r"\$\{(\w+)(?::([^}]*))?\}")   # ${VAR} or ${VAR:default}



def _expand_env(value):
    """Replace ${VAR} / ${VAR:default} in config values with environment variables."""
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    if isinstance(value, str):
        return _ENV_PATTERN.sub(lambda m: os.getenv(m.group(1), m.group(2) or ""), value)
    return value


def resolve_path(path: str | Path) -> Path:
    """Absolute paths are kept; relative ones are resolved against the project root, not the cwd."""
    p = Path(path)
    return p if p.is_absolute() else (ROOT_DIR / p).resolve()


@lru_cache
def load_config(path: str = "config.yaml") -> list[Any] | dict[Any, Any] | str | Any:
    """Read config.yaml from the project root, with env vars filled in. Cached."""
    file = Path(path) if Path(path).is_absolute() else ROOT_DIR / path
    if not file.exists():
        raise FileNotFoundError(f"Config not found: {file}")
    with open(file, encoding="utf-8") as f:
        return _expand_env(yaml.safe_load(f) or {})


# ---------- logging ----------
def get_logger(name: str, level: str | None = None) -> logging.Logger:
    """Logger that writes to console and src/logs/app.log. Safe to call many times."""
    logger = logging.getLogger(name)
    if logger.handlers:                      # already set up → avoid duplicate lines
        return logger

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger.setLevel(level or os.getenv("LOG_LEVEL", "INFO"))
    fmt = logging.Formatter("%(asctime)s | %(name)-10s | %(levelname)-7s | %(message)s")

    for handler in (logging.FileHandler(LOG_DIR / "app.log", encoding="utf-8"),
                    logging.StreamHandler()):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.propagate = False
    return logger


