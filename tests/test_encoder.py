from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cycapture.encoder import AudioClock, Feed, audio_shortfall, write_audio
from cycapture.frames import AUDIO_BYTES_PER_SEC


@pytest.mark.parametrize(
    "fps, windows, restart",
    [
        (60, [(30, 30)] * 4, False),  # capture is slower than requested output
        (30, [(60, 30)] * 4, False),  # intentional frame-rate reduction
        (30, [(30, 6)] * 2, True),  # persistent backpressure
        (30, [(30, 0)] * 2, True),  # a writer blocked inside stdin.write
        (30, [(0, 0)] * 4, False),  # stopped capture is not an encoder failure
        (30, [(30, 6), (30, 30), (30, 6)], False),  # transient slowness
        (30, [(30, 6), (0, 0), (30, 6)], False),  # capture outage resets streak
    ],
)
def test_feed_watchdog_recycles_only_sustained_encoder_backpressure(
    monkeypatch, fps, windows, restart
):
    """Distinguish stuck encoders from normal throttling and capture interruptions."""
    feed = Feed.__new__(Feed)
    feed.frames_written = 0
    feed.proc = Mock(pid=1234)
    feed.proc.poll.return_value = None
    source = SimpleNamespace(seq=0)
    clock = 0
    samples = iter([(0, 0), *windows])

    def wait(_):
        nonlocal clock
        sample = next(samples, None)
        if sample is None:
            return True
        capture_fps, written_fps = sample
        clock += 15
        source.seq += capture_fps * 15
        feed.frames_written += written_fps * 15
        return False

    feed._stopped = Mock(wait=wait)
    monkeypatch.setattr("cycapture.encoder.time.monotonic", lambda: clock)
    feed._watch_video(source, fps)
    assert feed.proc.kill.call_count == int(restart)


def test_feed_stop_unblocks_raw_video_writer():
    """A hung encoder cannot trap daemon cleanup in buffered stdin.close()."""
    import os
    import subprocess
    import sys
    import threading

    import numpy

    feed = Feed.__new__(Feed)
    feed.proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import signal, sys, time; "
            "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "print('ready', file=sys.stderr, flush=True); time.sleep(60)",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    read_fd, feed._audio_fd = os.pipe()
    feed._stopped = threading.Event()
    feed._ready = threading.Condition()
    feed._pump = Mock()
    feed._relay = []
    feed._watchdog = None
    feed.delay = 0
    feed.frames_written = 0
    results = []
    writer = threading.Thread(
        target=lambda: results.append(
            feed.write_frame(numpy.zeros(3_110_400, "uint8"))
        ),
        daemon=True,
    )
    try:
        assert feed.proc.stderr.readline() == b"ready\n"
        writer.start()
        writer.join(timeout=0.1)
        assert writer.is_alive()
        feed.stop()
        writer.join(timeout=1)
        assert not writer.is_alive()
        assert results == [False]
        assert feed.proc.poll() is not None
    finally:
        if feed.proc.poll() is None:
            feed.proc.kill()
            feed.proc.wait()
        writer.join(timeout=1)
        os.close(read_fd)


def test_feed_watchdog_kills_frozen_encoder_and_releases_writer(monkeypatch, caplog):
    """Exercise the real constructor, watchdog thread, process and raw-video pipe."""
    import os
    import signal
    import sys
    import threading
    import time

    import numpy

    monkeypatch.setattr("cycapture.encoder.FEED_WATCH_SECONDS", 0.2)
    monkeypatch.setattr(
        "cycapture.encoder.ffmpeg_command",
        lambda *args, **kwargs: [
            sys.executable,
            "-c",
            "import sys\nwhile sys.stdin.buffer.read(65536): pass",
        ],
    )

    def read_audio(pos, *args, **kwargs):
        time.sleep(0.01)
        return bytes(1920), pos + 1920, 0, 0

    audio = SimpleNamespace(live_position=lambda _: 0, read=read_audio)
    source = SimpleNamespace(seq=0)
    done = threading.Event()
    feed = Feed(5000, 30, "8M", audio, source_ring=source)

    def capture():
        while not done.wait(0.01):
            source.seq += 1

    def write():
        frame = numpy.zeros(230_400, "uint8")
        while not done.is_set() and feed.write_frame(frame):
            done.wait(1 / 30)

    publisher = threading.Thread(target=capture, daemon=True)
    writer = threading.Thread(target=write, daemon=True)
    try:
        publisher.start()
        writer.start()
        deadline = time.monotonic() + 2
        while feed.frames_written < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert feed.frames_written >= 3
        os.kill(feed.proc.pid, signal.SIGSTOP)
        feed.proc.wait(timeout=3)
        writer.join(timeout=1)
        assert not writer.is_alive()
        assert feed.proc.returncode == -signal.SIGKILL
        assert "recycling FFmpeg" in caplog.text
    finally:
        done.set()
        feed.stop()
        publisher.join(timeout=1)
        writer.join(timeout=1)


def test_vbv_args_spread_keyframes_over_the_buffer():
    from cycapture.encoder import vbv_args

    assert vbv_args("8M", 0.25) == ["-maxrate", "8000000", "-bufsize", "2000000"]
    assert vbv_args("6000k", 0.5) == ["-maxrate", "6000000", "-bufsize", "3000000"]
    assert vbv_args("50M", None) == []


def test_native_nv12_feed_skips_conversion_unless_resizing():
    from cycapture.encoder import ffmpeg_command, video_filter

    assert video_filter(1080, native=True) == "null"
    assert video_filter(720, native=True).startswith("scale=1280:720")
    assert "out_color_matrix=bt709" in video_filter(1080, native=False)
    native = ffmpeg_command(5000, 60, "50M", native=True)
    assert native[native.index("-pix_fmt") + 1] == "nv12"
    assert native[native.index("-vf") + 1] == "null"
    legacy = ffmpeg_command(5000, 60, "50M")
    assert legacy[legacy.index("-pix_fmt") + 1] == "bgr24"


def test_native_nv12_frames_encode_through_nvenc_command():
    import shutil
    import subprocess

    import pytest

    from cycapture.encoder import ffmpeg_command

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed")
    command = ffmpeg_command(5000, 30, "8M", native=True)
    command[-1:] = ["-"]
    command[command.index("-f", len(command) - 4) + 1] = "null"
    frame = bytes([16] * 1920 * 1080 + [128] * 1920 * 540)
    result = subprocess.run(command, input=frame * 3, capture_output=True)
    if b"nvenc" in result.stderr.lower() and result.returncode:
        pytest.skip("NVENC is unavailable")
    assert result.returncode == 0, result.stderr.decode()[-300:]


def test_audio_shortfall_ignores_jitter_and_pads_lasting_lag():
    assert (
        audio_shortfall(10.0, 10.0 * AUDIO_BYTES_PER_SEC - 0.1 * AUDIO_BYTES_PER_SEC)
        == 0
    )
    assert audio_shortfall(10.0, 11.0 * AUDIO_BYTES_PER_SEC) == 0

    pad = audio_shortfall(10.0, 9.0 * AUDIO_BYTES_PER_SEC)

    assert pad % 4 == 0
    behind = (
        10.0 * AUDIO_BYTES_PER_SEC - (9.0 * AUDIO_BYTES_PER_SEC + pad)
    ) / AUDIO_BYTES_PER_SEC
    assert 0 < behind < 0.05


@pytest.mark.parametrize("chunk_frames", [1, 48, 480, 4096])
def test_audio_clock_preserves_clean_pcm_across_arbitrary_reads(chunk_frames):
    import numpy

    wave = numpy.rint(
        20000 * numpy.sin(2 * numpy.pi * 13001 * numpy.arange(9600) / 48000)
    ).astype(numpy.int16)
    stereo = numpy.column_stack((wave, -wave))
    clock = AudioClock()
    output = []
    delivered = 0
    for pos in range(0, len(stereo), chunk_frames):
        chunk = stereo[pos : pos + chunk_frames].tobytes()
        # A healthy source may already have buffered audio at reader startup.
        elapsed = max(0, (pos + len(chunk) // 4) / 48000 - 0.06)
        converted = clock.process(chunk, elapsed, delivered)
        output.append(converted)
        delivered += len(converted)
    assert b"".join(output) == stereo[: -clock.RADIUS].tobytes()


def test_audio_clock_rejects_jitter_and_slowly_recovers_capture_drift():
    import numpy

    clock = AudioClock()
    delivered = 0
    previous_ratio = 1.0
    elapsed = 0
    for read in range(6000):
        # Alternating pipe-read sizes and delays must not impose 2% pitch steps.
        count = (48, 480, 912)[read % 3]
        elapsed += count / 48000 * 1.002
        arrival = elapsed + (0.025 if read % 2 else 0)
        out = clock.process(bytes(count * 4), arrival, delivered)
        delivered += len(out)
        assert abs(clock._ratio - previous_ratio) <= 0.00002 + 1e-12
        previous_ratio = clock._ratio
    assert 1.001 < clock._ratio < 1.004
    assert abs(elapsed - delivered / AUDIO_BYTES_PER_SEC) < 0.1
    assert numpy.frombuffer(out, numpy.int16).max() == 0


def test_audio_clock_retains_fractional_phase_and_treble_across_reads():
    import numpy

    ratio = 1.003
    phase = 2 * numpy.pi * 13001 / 48000
    wave = numpy.rint(12000 * numpy.sin(phase * numpy.arange(9600))).astype(numpy.int16)
    stereo = numpy.column_stack((wave, -wave))
    clock = AudioClock()
    clock._ratio = ratio
    parts = [
        clock.process(stereo[pos : pos + 333].tobytes(), 0, 0)
        for pos in range(0, len(stereo), 333)
    ]
    whole = AudioClock()
    whole._ratio = ratio
    assert b"".join(parts) == whole.process(stereo.tobytes(), 0, 0)
    actual = numpy.frombuffer(b"".join(parts), numpy.int16).reshape(-1, 2)
    expected = 12000 * numpy.sin(phase * numpy.arange(len(actual)) / ratio)
    assert numpy.max(numpy.abs(actual[32:-32, 0] - expected[32:-32])) < 12
    assert numpy.max(numpy.abs(actual[:, 0].astype(int) + actual[:, 1])) == 0


def test_audio_clock_fades_outages_across_short_reads_without_touching_clean_audio():
    import numpy

    clock = AudioClock()
    positive = numpy.full((480, 2), 20000, numpy.int16).tobytes()
    clock.smooth(positive)
    assert clock.smooth(positive) == positive
    clock.transition()
    pieces = [clock.smooth(bytes(48 * 4)) for _ in range(5)]
    fade = numpy.frombuffer(b"".join(pieces), numpy.int16).reshape(-1, 2)
    assert fade[0, 0] > 19990
    assert fade[-1, 0] == 0
    assert numpy.abs(numpy.diff(fade[:, 0].astype(int))).max() < 150
    clock.transition()
    resumed = numpy.frombuffer(clock.smooth(positive), numpy.int16).reshape(-1, 2)
    assert resumed[0, 0] < 10
    assert resumed[239, 0] == 20000


def test_audio_pipe_retries_short_writes_without_losing_or_swapping_samples(
    monkeypatch,
):
    written = bytearray()

    def short_write(fd, data):
        assert fd == 123
        count = min(7, len(data))
        written.extend(data[:count])
        return count

    monkeypatch.setattr("cycapture.encoder.os.write", short_write)
    chunk = bytes(range(256)) * 4
    write_audio(123, chunk)
    assert written == chunk


def test_audio_pump_bridges_ring_skips_capture_outages_and_recovery(monkeypatch):
    import threading

    import numpy

    positive = numpy.tile(numpy.array([20000, -20000], numpy.int16), (480, 1))
    negative = -positive
    reads = iter(
        [
            (positive.tobytes(), 0, 0.01),
            (negative.tobytes(), 1920, 0.01),
            (b"", 0, 0.1),
            (positive.tobytes(), 0, 0.01),
        ]
    )
    feed = Feed.__new__(Feed)
    feed._audio_fd = 123
    feed._stopped = threading.Event()
    now = 0.0
    count = 0

    def read(pos, *args, **kwargs):
        nonlocal now, count
        data, skipped, duration = next(reads)
        now += duration
        count += 1
        if count == 4:
            feed._stopped.set()
        return data, pos + len(data) + skipped, 0, skipped

    feed.audio_ring = SimpleNamespace(live_position=lambda _: 0, read=read)
    monkeypatch.setattr("cycapture.encoder.time.monotonic", lambda: now)
    output = []
    monkeypatch.setattr(
        "cycapture.encoder.os.write",
        lambda fd, data: output.append(bytes(data)) or len(data),
    )
    feed._pump_audio()
    assert len(output) == 4
    samples = numpy.frombuffer(b"".join(output), numpy.int16).reshape(-1, 2)
    assert numpy.max(numpy.abs(numpy.diff(samples.astype(int), axis=0))) < 1000
    assert numpy.all(samples[-1] == positive[-1])
