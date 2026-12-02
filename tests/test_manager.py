import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from cynthia.daemons.dman import DMan

from cycapture.manager import CapturePolicy, FreezeWatch


def test_stalled_daemons_detects_stale_frames_and_heartbeat():
    dman = DMan.__new__(DMan)
    alive = Mock()
    alive.is_alive.return_value = True
    now = 1000.0
    dman.resources = {"cycapture.video": SimpleNamespace(last_time_ns=int(900e9))}
    heartbeat = type("Heartbeat", (), {"MONITOR_HEARTBEAT": True})()
    heartbeat.process = alive
    heartbeat.ns = SimpleNamespace(run=True, heartbeat=now)
    heartbeat.started_at = 0.0
    dman._DMan__running_daemons = {
        "UVCDaemon": SimpleNamespace(
            process=alive, ns=SimpleNamespace(run=True), started_at=0.0
        ),
        "HeartbeatWorker": heartbeat,
    }
    dman._DMan__loaded_daemons = {
        "UVCDaemon": type("Capture", (), {"MANAGER_POLICY": CapturePolicy})
    }
    assert dman.stalled_daemons(now) == ["UVCDaemon"]

    dman.resources["cycapture.video"].last_time_ns = int(999e9)
    heartbeat.ns.heartbeat = 900.0
    assert dman.stalled_daemons(now) == ["HeartbeatWorker"]


def _freeze_dman(frame_hash=7, scores=None):
    """A manager with a live capture daemon whose ring publishes `frame_hash`."""
    import time
    from unittest.mock import AsyncMock

    dman = DMan.__new__(DMan)
    alive = Mock()
    alive.is_alive.return_value = True
    dman._DMan__running_daemons = {
        "UVCDaemon": SimpleNamespace(process=alive, ns=SimpleNamespace(run=True))
    }
    dman.resources = {
        "cycapture.video": SimpleNamespace(
            last_hash=frame_hash, last_time_ns=time.time_ns()
        )
    }
    dman.uns = SimpleNamespace(ssim_scores=scores or [("home", 0.5)])
    dman.context = SimpleNamespace(config={"uvc.freeze_seconds": 120})
    dman._DMan__loaded_daemons = {
        "UVCDaemon": type(
            "Capture", (), {"MANAGER_POLICY": CapturePolicy, "AUTO_RESTART": True}
        )
    }
    dman._last_restart = {}
    dman._recovery_attempts = {}
    dman._healthy_since = {}
    dman._rowan_incidents = {}
    dman._rowan_snapshot = ()
    dman._contained = set()
    dman._intentional_stops = set()
    dman._shutting_down = False
    dman._needs_restart = set()
    dman.restart_daemon = AsyncMock(return_value=True)
    dman.notify = AsyncMock()
    return dman


def manager():
    return _freeze_dman()


def worker():
    process = Mock()
    process.is_alive.return_value = True
    process.terminate.side_effect = lambda: setattr(
        process.is_alive, "return_value", False
    )
    return SimpleNamespace(process=process, ns=SimpleNamespace(run=True))


def test_frozen_picture_resets_capture_and_notifies_with_backoff(monkeypatch):
    import asyncio
    import time

    dman = _freeze_dman()
    now = time.time()
    clock = SimpleNamespace(monotonic=lambda: clock.now, now=0)
    monkeypatch.setattr("cynthia.daemons.dman.time", clock)

    async def at(offset, frame_hash=None):
        clock.now = offset
        if frame_hash is not None:
            dman.resources["cycapture.video"].last_hash = frame_hash
        dman.resources["cycapture.video"].last_time_ns = int((now + offset) * 1e9)
        return await dman.manager_policies["UVCDaemon"].monitor(now + offset)

    async def run():
        assert await at(0) is None
        assert await at(119) is None
        assert await at(121) == "frozen"
        dman.restart_daemon.assert_awaited_once_with("UVCDaemon")
        assert "frozen" in dman.notify.await_args.args[0]
        # A reset card shows a few new pictures before freezing again
        assert await at(125, 8) is None
        assert await at(126, 7) is None
        assert await at(300) is None  # the second wait is doubled
        assert await at(367) == "frozen"
        assert dman.notify.await_count == 1
        assert await at(367 + 481) == "frozen"
        assert "still frozen after 3" in dman.notify.await_args.args[0]
        for i in range(5):
            result = await at(900 + i, 100 + i)
        assert result == "recovered"
        assert "moving again" in dman.notify.await_args.args[0]

    asyncio.run(run())
    assert dman.restart_daemon.await_count == 3


def test_freeze_ignores_no_signal_stale_frames_and_disabled_setting():
    import asyncio
    import time

    now = time.time()
    no_signal = _freeze_dman(scores=[("elgato_no_signal", 0.99)])
    stale = _freeze_dman()
    stale.resources["cycapture.video"].last_time_ns = int((now - 60) * 1e9)
    disabled = _freeze_dman()
    disabled.context.config["uvc.freeze_seconds"] = 0

    async def run():
        for dman in (no_signal, stale, disabled):
            for offset in (0, 200, 1000):
                if dman is not stale:
                    dman.resources["cycapture.video"].last_time_ns = int(
                        (now + offset) * 1e9
                    )
                assert (
                    await dman.manager_policies["UVCDaemon"].monitor(now + offset)
                    is None
                )
            dman.restart_daemon.assert_not_awaited()

    asyncio.run(run())


def test_frozen_capture_stops_after_bounded_repairs(monkeypatch):
    clock = SimpleNamespace(now=0, monotonic=lambda: clock.now)
    monkeypatch.setattr("cynthia.daemons.dman.time", clock)
    dman = manager()
    daemon = worker()
    dman.running_daemons["UVCDaemon"] = daemon
    dman.resources = {"cycapture.video": SimpleNamespace(last_hash=1, last_time_ns=0)}
    dman.uns = SimpleNamespace(ssim_scores=[("home", 0.5)])
    dman.context = SimpleNamespace(config={"uvc.freeze_seconds": 120})
    dman.restart_daemon = AsyncMock(return_value=True)
    dman.notify = AsyncMock()

    async def run():
        for clock.now in (1, 122, 363, 844, 1805):
            dman.resources["cycapture.video"].last_time_ns = int(clock.now * 1e9)
            await dman.manager_policies["UVCDaemon"].monitor(clock.now)
        assert dman.restart_daemon.await_count == 3
        assert dman.rowan_failures[0]["reason"] == "capture frozen"
        assert "UVCDaemon" not in dman.running_daemons
        assert "UVCDaemon" in dman._contained

    asyncio.run(run())


def test_frozen_capture_with_existing_incident_does_not_restart(monkeypatch):
    clock = SimpleNamespace(now=0, monotonic=lambda: clock.now)
    monkeypatch.setattr("cynthia.daemons.dman.time", clock)
    dman = manager()
    dman.running_daemons["UVCDaemon"] = worker()
    incident = {"daemon": "UVCDaemon", "reason": "capture frozen"}
    dman._rowan_incidents["UVCDaemon"] = incident

    async def run():
        for clock.now in (1, 122):
            dman.resources["cycapture.video"].last_time_ns = int(clock.now * 1e9)
            await dman.manager_policies["UVCDaemon"].monitor(clock.now)
        dman.restart_daemon.assert_not_awaited()
        dman.notify.assert_not_awaited()
        assert dman._rowan_incidents["UVCDaemon"] == incident
        assert "UVCDaemon" in dman._contained

    asyncio.run(run())
