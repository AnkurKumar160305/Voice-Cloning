"""Download ASVspoof 2019 LA dataset via kagglehub and configure ASVSPOOF_LA_DIR in .env."""

from __future__ import annotations

import os
import re
from pathlib import Path

import kagglehub

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"


def find_la_root(download_path: Path) -> Path:
    """Locate the ASVspoof 2019 LA directory inside the downloaded Kaggle dataset."""
    candidates = [
        download_path,
        download_path / "LA",
        download_path / "LA" / "LA",
        download_path / "ASVspoof2019_LA",
    ]
    for cand in candidates:
        if (cand / "ASVspoof2019_LA_cm_protocols").exists():
            return cand

    # Fallback: search up to 3 levels deep for ASVspoof2019_LA_cm_protocols
    for proto_dir in download_path.rglob("ASVspoof2019_LA_cm_protocols"):
        if proto_dir.is_dir():
            return proto_dir.parent

    return download_path


def update_env_dataset_path(la_root: Path) -> None:
    """Set or update ASVSPOOF_LA_DIR in .env without disturbing other keys."""
    if ENV_PATH.exists():
        content = ENV_PATH.read_text(encoding="utf-8")
    else:
        content = ""

    new_line = f"ASVSPOOF_LA_DIR={la_root}"
    if re.search(r"^ASVSPOOF_LA_DIR=.*$", content, flags=re.MULTILINE):
        content = re.sub(
            r"^ASVSPOOF_LA_DIR=.*$",
            lambda _: new_line,
            content,
            flags=re.MULTILINE,
        )
    else:
        if content and not content.endswith("\n"):
            content += "\n"
        content += new_line + "\n"

    ENV_PATH.write_text(content, encoding="utf-8")


def main() -> None:
    print("[VOICEGUARD] Downloading awsaf49/asvpoof-2019-dataset via kagglehub...")
    path = Path(kagglehub.dataset_download("awsaf49/asvpoof-2019-dataset"))
    print("Path to dataset files:", path)

    la_root = find_la_root(path)
    print("Resolved ASVspoof 2019 LA root:", la_root)

    update_env_dataset_path(la_root)
    print(f"Updated ASVSPOOF_LA_DIR in {ENV_PATH}")


if __name__ == "__main__":
    main()
