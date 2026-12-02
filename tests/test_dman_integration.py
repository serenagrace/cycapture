import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
from cynthia.daemons import dman as dman_module
from cynthia.plugins import Plugin, PluginManager, read_manifest
from cynthia.utils.config import Config
from cynthia.utils.namespace import Namespace

from cycapture import audio, frames, uvc


def test_dman_uses_capture_plugin_and_its_rings(monkeypatch, tmp_path):
    class FakeUVC:
        def __init__(self, usb_id):
            self.cap = None
            self.native = False
            self.capturing = False

        async def setup(self, *args, **kwargs):
            self.cap = True

        def describe(self):
            return "fake"

        def start_capture(self, ring, native_ring):
            slot = ring.begin_write()
            ring.view(slot)[:] = 7
            ring.end_write(slot, 1, 2)
            self.capturing = True

        def stop_capture(self):
            self.capturing = False
            return True

        def release(self):
            self.cap = None

    monkeypatch.setattr(uvc, "UVC", FakeUVC)
    monkeypatch.setattr(audio, "find_audio_device", lambda env: None)
    monkeypatch.setattr(frames.FB0, "shape", lambda: (4, 4, 3))
    monkeypatch.setattr(frames.FB0, "native_shape", lambda: (6, 4))
    plugins = PluginManager(tmp_path / "plugins.toml")
    plugins.active["cycapture"] = read_manifest(
        Path(__file__).resolve().parents[1],
        Plugin("cycapture", "https://github.com/serenagrace/cycapture.git"),
    )
    context = SimpleNamespace(
        plugins=plugins,
        config=Config({}),
        env=Namespace({}),
        args=Namespace({}),
        drive_path=str(tmp_path),
    )
    manager = dman_module.DMan(context)

    async def run():
        try:
            await manager.start_services()
            assert type(manager.ring) is frames.FrameRing
            assert type(manager.audio_ring) is frames.AudioRing
            assert type(manager.running_daemons["UVCDaemon"]) is uvc.UVCDaemon
            assert type(manager.running_daemons["AudioDaemon"]) is audio.AudioDaemon
            async with asyncio.timeout(5):
                while manager.ring.seq == 0:
                    await asyncio.sleep(0.05)
            claim = manager.ring.wait_frame(0, 0.1)
            assert claim.frame[0, 0, 0] == 7
            claim.release()
            assert (await manager.request("UVCDaemon", "status"))[
                "capture_mode"
            ] == "fake"
        finally:
            await manager.stop_daemons()

    asyncio.run(run())


def test_dman_disables_capture_when_ring_provider_fails(monkeypatch, tmp_path):
    def fail():
        raise MemoryError("capture rings unavailable")

    monkeypatch.setattr(frames, "create_rings", fail)
    monkeypatch.setattr(dman_module.FB0, "shape", lambda: (4, 4, 3))
    monkeypatch.setattr(dman_module.FB0, "native_shape", lambda: (6, 4))
    monkeypatch.setattr(dman_module.DMan, "run_daemons", lambda self: None)
    plugins = PluginManager(tmp_path / "plugins.toml")
    plugins.active["cycapture"] = read_manifest(
        Path(__file__).resolve().parents[1],
        Plugin("cycapture", "https://github.com/serenagrace/cycapture.git"),
    )
    context = SimpleNamespace(
        plugins=plugins,
        config=Config({}),
        env=Namespace({}),
        args=Namespace({}),
        drive_path=str(tmp_path),
    )
    manager = dman_module.DMan(context)
    try:
        assert "cycapture" in plugins.disabled
        assert manager.ring is None
        assert manager.native_ring is None
        assert manager.audio_ring is None
        assert "UVCDaemon" not in manager.loaded_daemons
        assert "AudioDaemon" not in manager.loaded_daemons
    finally:
        asyncio.run(manager.stop_daemons())


def test_frame_ring_unlinks_partial_allocation_on_failure(monkeypatch):
    shared_memory = frames.shared_memory.SharedMemory
    names = []

    def allocate(*args, **kwargs):
        if names:
            raise OSError("allocation failed")
        block = shared_memory(*args, **kwargs)
        names.append(block.name)
        return block

    monkeypatch.setattr(frames.shared_memory, "SharedMemory", allocate)
    with pytest.raises(OSError, match="allocation failed"):
        frames.FrameRing((4, 4), slots=3)
    with pytest.raises(FileNotFoundError):
        shared_memory(name=names[0])
