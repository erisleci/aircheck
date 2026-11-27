"""The only Jellyfin call the app makes: ask it to rescan the libraries."""

from __future__ import annotations

import logging

import httpx

from .config import Settings

log = logging.getLogger(__name__)


def refresh_library(settings: Settings) -> bool:
    if settings.jellyfin_api_key is None:
        log.info("JELLYFIN_API_KEY not set, skipping library refresh")
        return False
    token = settings.jellyfin_api_key.get_secret_value()
    try:
        r = httpx.post(
            f"{settings.jellyfin_url.rstrip('/')}/Library/Refresh",
            headers={"Authorization": f'MediaBrowser Token="{token}"'},
            timeout=15,
        )
        r.raise_for_status()
        return True
    except httpx.HTTPError as e:
        log.warning("jellyfin refresh failed: %s", e)
        return False
