import asyncio
import time
from types import SimpleNamespace

from cycapture.timing import SnapshotHistory, overlay_delay_ms


def test_snapshot_history_tracks_delays_and_fresh_obs_sync():
    async def run():
        uns = SimpleNamespace(pressed_buttons=["A"])
        history = SnapshotHistory(uns, "pressed_buttons", 100, 300)
        task = asyncio.create_task(history.run())
        try:
            await asyncio.sleep(0.35)
            uns.pressed_buttons = ["B"]
            await asyncio.sleep(0.15)
            assert history.read() == ["B"]
            assert history.read(delayed=True) == ["B"]
            assert history.read(delayed=True, feed="obs") == ["A"]
            uns.obs_overlay_sync = {"delay_ms": 100, "at": time.monotonic()}
            assert history.read(delayed=True, feed="obs") == ["B"]
            uns.obs_overlay_sync["at"] -= 31
            assert overlay_delay_ms(uns, 300) == 300
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())
