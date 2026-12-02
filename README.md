# CyCapture

[![Cynthia](https://img.shields.io/github/v/release/serenagrace/cynthia?label=Cynthia)](https://github.com/serenagrace/cynthia)
[![Tests](https://github.com/serenagrace/cycapture/actions/workflows/tests.yml/badge.svg)](https://github.com/serenagrace/cycapture/actions/workflows/tests.yml)

CyCapture provides capture-card video and audio for Cynthia, including shared
frame and audio rings.

## Installation

Install the system packages for your platform:

```bash
# Debian / Ubuntu
sudo apt install ffmpeg v4l-utils usbutils

# Arch Linux
sudo pacman -S ffmpeg v4l-utils usbutils
```

Install Cynthia 2.0.4 or a compatible later 2.x version with Python 3.11,
add CyCapture to `plugins.toml`, and restart as the non-root
virtual-environment owner:

```toml
plugins = ["serenagrace/cycapture"]
```

Shorthand requires Cynthia 2.0.3 or later. Merge entries into your existing
`plugins` array. Older hosts require explicitly named `[[plugins]]`
entries with full GitHub URLs.

The existing `uvc` and `audio` configuration sections remain unchanged. Set
`ELGATO_USB_ID` in the working-directory `.env` to enable USB reset, and
optionally set `AUDIO_DEVICE` to override automatic ALSA device discovery.

See Cynthia's [plugin guide](https://github.com/serenagrace/cynthia/blob/master/docs/plugins.md)
for installation and updates.

## Development

Install the Python 3.11 development dependencies, then run
`env/bin/pre-commit install --install-hooks` to enable formatting checks on
commits and pushes. Activate `env` before running `bin/black.sh` to format the
project.

Licensed under GPL-3.0-or-later; see [LICENSE](LICENSE).
