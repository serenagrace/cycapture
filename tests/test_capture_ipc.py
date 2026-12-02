import asyncio
import io
import multiprocessing
import os
import threading
import time
from types import SimpleNamespace

import pytest
from cynthia.utils.config import Config
from cynthia.utils.ipc import (
    Client,
    DaemonTimeout,
    DaemonUnavailable,
)
from cynthia.utils.namespace import Namespace

from cycapture.audio import AudioDaemon
from cycapture.uvc import UVC, UVCDaemon


def test_uvc_resets_usb_only_when_id_is_configured(monkeypatch):
    from unittest.mock import AsyncMock, Mock

    from cycapture import uvc

    run = Mock()
    monkeypatch.setattr(uvc.subprocess, "run", run)
    monkeypatch.setattr(uvc.asyncio, "sleep", AsyncMock())
    monkeypatch.setattr(
        uvc.cv2,
        "VideoCapture",
        Mock(
            return_value=Mock(
                get=Mock(return_value=0), read=Mock(return_value=(False, None))
            )
        ),
    )
    for usb_id, expected in (("0fd9:009b", 1), (None, 0)):
        run.reset_mock()
        asyncio.run(uvc.UVC(usb_id).setup())
        assert run.call_count == expected
        if expected:
            run.assert_called_once_with(
                ["usbreset", usb_id], capture_output=True, text=True
            )


class EmptyRing:
    def wait_frame(self, sequence, timeout):
        time.sleep(timeout)
        return None


def manager_for(manager, path, classes, settings=None, env=None):
    return SimpleNamespace(
        context=SimpleNamespace(
            config=Config(settings or {}),
            env=Namespace(env or {}),
            args=Namespace({}),
            drive_path=None,
        ),
        uns=manager.Namespace(),
        namespaces=manager.dict(),
        pending_state={},
        resources={
            "cycapture.video": EmptyRing(),
            "cycapture.native": EmptyRing(),
            "cycapture.audio": EmptyRing(),
        },
        endpoints={
            cls.__name__: str(path / (cls.__name__ + ".sock")) for cls in classes
        },
    )


async def wait_ready(client, name):
    async with asyncio.timeout(5):
        while True:
            try:
                await client.request(name, "ready", timeout=0.5)
                return
            except DaemonUnavailable:
                await asyncio.sleep(0.05)


def stop(daemons):
    for daemon in daemons:
        daemon.ns.run = False
    for daemon in daemons:
        daemon.process.join(7)
        if daemon.process.is_alive():
            daemon.process.kill()
            daemon.process.join(2)
        daemon.close()


def test_real_capture_child_recovery_and_cancelled_hang(monkeypatch, tmp_path):
    starts = multiprocessing.Value("i", 0)
    entered = multiprocessing.Event()
    release = multiprocessing.Event()

    class FakeUVC:
        def __init__(self, usb_id):
            self.cap = None
            self.native = False
            self.capturing = False

        async def setup(self, *args, **kwargs):
            entered.set()
            while not release.is_set():
                await asyncio.sleep(0.02)
            self.cap = True

        def describe(self):
            return "fake"

        def start_capture(self, *args):
            with starts.get_lock():
                starts.value += 1
            self.capturing = True

        def stop_capture(self):
            self.capturing = False
            return True

        def release(self):
            self.cap = None

    monkeypatch.setattr("cycapture.uvc.UVC", FakeUVC)
    with multiprocessing.Manager() as manager:
        dman = manager_for(manager, tmp_path, [UVCDaemon])
        daemon = UVCDaemon(dman)

        async def run():
            client = Client(dman.endpoints, backoff=0)
            await wait_ready(client, "UVCDaemon")
            assert entered.wait(1)
            assert (await client.request("UVCDaemon", "status"))["capture_mode"] is None
            with pytest.raises(DaemonTimeout):
                await client.request("UVCDaemon", "recover", timeout=0.2)
            async with asyncio.timeout(2):
                while daemon.ns.run:
                    await asyncio.sleep(0.01)
            release.set()
            await asyncio.sleep(0.5)
            assert starts.value == 0

        try:
            asyncio.run(run())
        finally:
            release.set()
            stop([daemon])


def test_capture_recovery_stops_old_worker_before_starting_new(monkeypatch, tmp_path):
    generations = multiprocessing.Value("i", 0)
    active = multiprocessing.Value("i", 0)
    overlap = multiprocessing.Value("i", 0)

    class FakeUVC:
        def __init__(self, usb_id):
            self.cap = None
            self.native = False
            self.capturing = False

        async def setup(self, *args, **kwargs):
            self.cap = True

        def describe(self):
            return "fake"

        def start_capture(self, *args):
            with active.get_lock():
                active.value += 1
                overlap.value = max(overlap.value, active.value)
            with generations.get_lock():
                generations.value += 1
            self.capturing = True

        def stop_capture(self):
            if self.capturing:
                with active.get_lock():
                    active.value -= 1
                self.capturing = False
            return True

        def release(self):
            self.cap = None

    monkeypatch.setattr("cycapture.uvc.UVC", FakeUVC)
    with multiprocessing.Manager() as manager:
        dman = manager_for(manager, tmp_path, [UVCDaemon])
        daemon = UVCDaemon(dman)

        async def run():
            client = Client(dman.endpoints, backoff=0)
            await wait_ready(client, "UVCDaemon")
            async with asyncio.timeout(5):
                while generations.value < 1:
                    await asyncio.sleep(0.05)
            assert (await client.request("UVCDaemon", "recover"))["restarted"]
            async with asyncio.timeout(5):
                while generations.value < 2:
                    await asyncio.sleep(0.05)
            assert overlap.value == 1
            assert (await client.request("UVCDaemon", "status"))[
                "capture_mode"
            ] == "fake"

        try:
            asyncio.run(run())
        finally:
            stop([daemon])


def test_stopped_setup_does_not_reopen_after_blocked_native_read(monkeypatch):
    entered, release, stopped = threading.Event(), threading.Event(), threading.Event()
    opens = []

    class Capture:
        def read(self):
            entered.set()
            release.wait()
            return False, None

    monkeypatch.setattr(UVC, "_open", lambda *args: opens.append(args) or Capture())

    async def no_sleep(_):
        pass

    monkeypatch.setattr("cycapture.uvc.asyncio.sleep", no_sleep)
    capture = UVC()
    thread = threading.Thread(
        target=lambda: asyncio.run(capture.setup(running=lambda: not stopped.is_set()))
    )
    thread.start()
    try:
        assert entered.wait(2)
        stopped.set()
        release.set()
        thread.join(2)
        assert not thread.is_alive()
        assert len(opens) == 1
    finally:
        release.set()
        thread.join(2)


def test_audio_child_publishes_to_ring_with_fake_source(monkeypatch, tmp_path):
    with multiprocessing.Manager() as manager:
        dman = manager_for(manager, tmp_path, [AudioDaemon])
        dman.uns.audio_listeners = 1
        dman.uns.audio_writes = 0

        class AudioSink:
            def write(self, data, timestamp):
                if data:
                    dman.uns.audio_writes += 1

        class FakeProcess:
            def __init__(self, *args, **kwargs):
                self.stdout = os.fdopen(os.dup(read_fd), "rb", buffering=0)
                self.stderr = io.BytesIO()
                self.stopped = False

            def poll(self):
                return 0 if self.stopped else None

            def terminate(self):
                self.stopped = True

            def wait(self, timeout=None):
                return 0

        read_fd, write_fd = os.pipe()
        os.write(write_fd, bytes(1920))
        dman.resources["cycapture.audio"] = AudioSink()
        monkeypatch.setattr("cycapture.audio.find_audio_device", lambda env: "fake")
        monkeypatch.setattr("cycapture.audio.subprocess.Popen", FakeProcess)
        daemon = AudioDaemon(dman)

        async def run():
            client = Client(dman.endpoints, backoff=0)
            await wait_ready(client, "AudioDaemon")
            async with asyncio.timeout(5):
                while not dman.uns.audio_writes:
                    await asyncio.sleep(0.05)
            assert (await client.request("AudioDaemon", "status"))["capturing"]

        try:
            asyncio.run(run())
        finally:
            stop([daemon])
            os.close(read_fd)
            os.close(write_fd)
