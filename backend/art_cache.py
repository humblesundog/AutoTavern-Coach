"""Local disk cache proxy for HearthstoneJSON card artwork (graceful offline fallback)."""

from __future__ import annotations

import re
from pathlib import Path

import httpx

_CARD_ID_RE = re.compile(r"^[A-Za-z0-9_]+$")

ART_ENDPOINTS = {
    "art": ("https://art.hearthstonejson.com/v1/256x/{card_id}.webp", "image/webp", ".webp"),
    "tile": ("https://art.hearthstonejson.com/v1/tiles/{card_id}.webp", "image/webp", ".webp"),
    "render_zh": (
        "https://art.hearthstonejson.com/v1/render/latest/zhCN/256x/{card_id}.png",
        "image/png",
        ".png",
    ),
}


class ArtCache:
    def __init__(self, cache_dir: str | Path = "data/art_cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._client = httpx.Client(timeout=8.0, follow_redirects=True)

    def get_image(self, kind: str, card_id: str) -> tuple[bytes, str] | None:
        if kind not in ART_ENDPOINTS or not _CARD_ID_RE.match(card_id):
            return None
        url_tpl, mime, ext = ART_ENDPOINTS[kind]
        local_path = self.cache_dir / kind / f"{card_id}{ext}"
        if local_path.is_file():
            return local_path.read_bytes(), mime

        url = url_tpl.format(card_id=card_id)
        try:
            resp = self._client.get(url)
            if resp.status_code == 200 and resp.content:
                local_path.parent.mkdir(parents=True, exist_ok=True)
                local_path.write_bytes(resp.content)
                return resp.content, mime
        except Exception:
            return None
        return None
