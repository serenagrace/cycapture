"""Capture-owned health and bounded freeze recovery for Cynthia's manager."""

import logging
import time

from cynthia.utils.config import Config

from .streamcfg import init_settings, parse_fps, parse_height, setting, shows_no_signal

logger = logging.getLogger(__name__)
FREEZE_MAX_DOUBLINGS = 4
FREEZE_RECOVER_CHANGES = 5
FREEZE_ESCALATE_ATTEMPTS = 3
FREEZE_FRESH_SECONDS = 5


def describe_seconds(seconds):
    return f"{seconds:.0f} s" if seconds < 120 else f"{seconds / 60:.0f} min"


class FreezeWatch:
    def __init__(self):
        self.hash = None
        self.since = None
        self.frozen_at = None
        self.attempts = 0
        self.changes = 0

    def update(self, frame_hash, now, timeout, excused=False):
        if timeout <= 0 or not frame_hash:
            self.__init__()
            return None
        if frame_hash != self.hash:
            self.hash, self.since = frame_hash, now
            if self.frozen_at is None:
                return None
            self.changes += 1
            if self.changes < FREEZE_RECOVER_CHANGES:
                return None
            self.frozen_at = None
            self.attempts = 0
            self.changes = 0
            return "recovered"
        if excused or self.since is None:
            self.since = now
            return None
        wait = timeout * 2 ** min(self.attempts, FREEZE_MAX_DOUBLINGS)
        if now - self.since < wait:
            return None
        if self.frozen_at is None:
            self.frozen_at = self.since
        self.attempts += 1
        self.changes = 0
        self.since = now
        return "frozen"


class CapturePolicy:
    def __init__(self, manager, name):
        self.manager = manager
        self.name = name
        self.watch = FreezeWatch()

    def initialize(self):
        init_settings(self.manager.uns, self.manager.context.config)

    def configure(self, settings, failures):
        manager = self.manager
        config = Config(
            settings, registry=getattr(manager.context.config, "registry", None)
        )
        for key, parser, owner in (
            ("web_fps", parse_fps, "CYStream"),
            ("web_height", parse_height, "CYStream"),
            ("obs_fps", parse_fps, "OBSFeedDaemon"),
            ("obs_height", parse_height, "OBSFeedDaemon"),
        ):
            try:
                value = parser(config.get(key, setting(manager.uns, key)))
                if owner not in manager.endpoints:
                    setattr(manager.uns, key, value)
            except (TypeError, ValueError):
                failures[key] = (
                    "Invalid media setting; previous runtime value retained."
                )

    def stalled(self, now):
        manager = self.manager
        daemon = manager.running_daemons.get(self.name)
        if (
            daemon is None
            or manager.resources.get("cycapture.video") is None
            or not daemon.process.is_alive()
            or not daemon.ns.run
        ):
            return []
        last = max(
            getattr(daemon, "started_at", now),
            manager.resources["cycapture.video"].last_time_ns / 1e9,
        )
        return [self.name] if now - last > manager.STALL_TIMEOUT else []

    def healthy(self):
        return self.watch.frozen_at is None

    def health(self, failures):
        manager = self.manager
        result = {"frame_age_seconds": None, "capture_frozen": None}
        daemon = manager.running_daemons.get(self.name)
        if (
            daemon is None
            or not daemon.process.is_alive()
            or not daemon.ns.run
            or self.name in manager._contained
            or self.name in manager._intentional_stops
        ):
            return result
        if manager.resources.get("cycapture.video") is not None:
            timestamp, now = (
                manager.resources["cycapture.video"].last_time_ns,
                time.time_ns(),
            )
            if isinstance(timestamp, int) and 0 < timestamp <= now:
                result["frame_age_seconds"] = (now - timestamp) / 1e9
        result["capture_frozen"] = self.watch.frozen_at is not None
        return result

    async def monitor(self, now=None):
        manager = self.manager
        now = time.time() if now is None else now
        daemon = manager.running_daemons.get(self.name)
        if (
            daemon is None
            or manager.resources.get("cycapture.video") is None
            or not daemon.process.is_alive()
        ):
            return None
        timeout = float(manager.context.config.get("uvc.freeze_seconds", 120))
        watch = self.watch
        frozen_at = watch.frozen_at
        stale = (
            now - manager.resources["cycapture.video"].last_time_ns / 1e9
            > FREEZE_FRESH_SECONDS
        )
        event = watch.update(
            manager.resources["cycapture.video"].last_hash,
            now,
            timeout,
            excused=stale or shows_no_signal(manager.uns),
        )
        if event == "frozen":
            frozen_for = describe_seconds(now - watch.frozen_at)
            if (
                len(manager._recovery_attempts.get(self.name, ()))
                >= manager.RECOVERY_LIMIT
                or self.name in manager._guardian_incidents
            ):
                logger.error("Capture remains frozen; local recovery is exhausted.")
            else:
                logger.error(
                    "Capture picture unchanged for %s; resetting card (attempt %d).",
                    frozen_for,
                    watch.attempts,
                )
                if watch.attempts == 1:
                    await manager._notify(
                        f"🧊 The capture picture has been frozen for {frozen_for} "
                        "while frames kept arriving. Resetting the capture card.",
                        alert=True,
                    )
                elif watch.attempts == FREEZE_ESCALATE_ATTEMPTS:
                    await manager._notify(
                        f"🧊 The capture is still frozen after {watch.attempts} card "
                        f"resets ({frozen_for}). Check the Switch and the HDMI cable; "
                        "one further freeze will stop automatic resets.",
                        alert=True,
                    )
            await manager._attempt_recovery(
                self.name,
                persistent=True,
                operation="recover",
                reason="capture frozen",
            )
        elif event == "recovered":
            logger.info("Capture picture is moving again.")
            await manager._notify(
                "✅ The capture picture is moving again after "
                f"{describe_seconds(now - frozen_at)}."
            )
        return event
