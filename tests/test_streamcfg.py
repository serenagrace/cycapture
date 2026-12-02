from types import SimpleNamespace

import pytest

from cycapture.streamcfg import (
    CV_FPS,
    capture_mode,
    init_settings,
    parse_fps,
    parse_height,
)


def uns(**values):
    state = dict(
        web_viewers=0,
        obs_active=False,
        web_fps=30,
        web_height=720,
        obs_fps=60,
        obs_height=1080,
    )
    return SimpleNamespace(**{**state, **values})


def test_capture_ignores_endpoints_that_are_not_running():
    state = uns()
    assert capture_mode(state) == (1080, 30)  # no 720p30 on the card
    state.web_viewers = 1
    state.web_height = 480
    assert capture_mode(state) == (1080, 30)  # CV needs 720p regardless
    state.obs_active = True
    assert capture_mode(state) == (1080, 60)
    state.obs_fps = 30
    state.obs_height = 720
    assert capture_mode(state) == (1080, 30)
    state.obs_fps = 60
    assert capture_mode(state) == (720, 60)


def test_web_viewers_never_raise_the_mode_over_a_running_obs():
    state = uns(web_viewers=2)
    state.web_height = 1080
    state.web_fps = 60
    assert capture_mode(state) == (1080, 60)  # web alone may ask for 60
    state.obs_height = 720
    state.obs_fps = 30
    state.obs_active = True
    assert capture_mode(state) == (1080, 30)
    assert CV_FPS == 30


def test_settings_parse_and_reject_bad_values():
    assert parse_height("720p") == 720
    assert parse_fps("60fps") == 60
    for bad in ("abc", "999"):
        with pytest.raises(ValueError):
            parse_height(bad)
    with pytest.raises(ValueError):
        parse_fps(45)
    state = SimpleNamespace()
    init_settings(state, {"web_fps": 99, "obs_height": "720"})
    assert (state.web_fps, state.obs_height, state.obs_fps) == (30, 720, 60)
