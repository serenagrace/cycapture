# CyCapture

CyCapture provides capture-card video and audio for Cynthia, including shared
frame and audio rings. It requires a Cynthia build with plugin frame-provider
support; older releases cannot activate it. Without an active provider,
Cynthia does not create capture rings or start capture workers.

Add the following to Cynthia's `plugins.toml` and restart Cynthia:

```toml
[[plugins]]
name = "cycapture"
repository = "https://github.com/serenagrace/cycapture.git"
```

The existing `uvc` and `audio` configuration sections remain unchanged. Set
`ELGATO_USB_ID` in the working-directory `.env` to enable USB reset, and
optionally set `AUDIO_DEVICE` to override automatic ALSA device discovery.

CyCapture uses Python 3.11, FFmpeg and Linux capture devices. Its Python
requirements are listed in `pyproject.toml`. Run its offline tests with
`python -m pytest`. For development, install `.[dev]` and run
`pre-commit install` to enable the Black and isort hooks.

Licensed under GPL-3.0-or-later; see [LICENSE](LICENSE).
