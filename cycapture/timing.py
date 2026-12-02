"""Keep overlay data synchronized with the capture video."""

import asyncio
import time
from collections import deque

OBS_SYNC_MAX_DELAY_MS = 10000
OBS_SYNC_TTL_SECONDS = 30
SAMPLE_SECONDS = 0.05


def overlay_delay_ms(uns, fallback):
    """Use a fresh measured OBS delay, or the configured fallback."""
    sync = getattr(uns, "obs_overlay_sync", None)
    if (
        sync
        and 0 <= time.monotonic() - sync["at"] <= OBS_SYNC_TTL_SECONDS
        and 0 <= sync["delay_ms"] <= OBS_SYNC_MAX_DELAY_MS
    ):
        return sync["delay_ms"]
    return fallback


class SnapshotHistory:
    """Sample shared values for web and OBS views delayed behind capture."""

    def __init__(self, uns, attribute, web_delay_ms, obs_delay_ms):
        self.uns = uns
        self.attribute = attribute
        self.web_delay_ms = web_delay_ms
        self.obs_delay_ms = obs_delay_ms
        self.samples = deque(
            maxlen=int(
                max(web_delay_ms, obs_delay_ms, OBS_SYNC_MAX_DELAY_MS)
                / SAMPLE_SECONDS
                / 1000
            )
            + 40
        )

    async def run(self):
        while True:
            self.samples.append(
                (time.monotonic(), list(getattr(self.uns, self.attribute, None) or []))
            )
            await asyncio.sleep(SAMPLE_SECONDS)

    def read(self, delayed=False, feed="web"):
        delay = (
            overlay_delay_ms(self.uns, self.obs_delay_ms)
            if feed == "obs"
            else self.web_delay_ms
        )
        if delayed and delay and self.samples:
            cutoff = time.monotonic() - delay / 1000
            for timestamp, values in reversed(self.samples):
                if timestamp <= cutoff:
                    return values
            return []
        return list(getattr(self.uns, self.attribute, None) or [])


def configured_delays(config):
    """Read browser and OBS overlay delays from Cynthia's configuration."""
    return (
        max(
            0, int(config.get("cystream.delay_ms", config.get("stream_delay_ms", 1000)))
        ),
        max(
            0,
            int(config.get("obsfeed.delay_ms", config.get("obs_feed_delay_ms", 0)))
            + int(
                config.get("obs.overlay_lag_ms", config.get("obs_overlay_lag_ms", 0))
            ),
        ),
    )
