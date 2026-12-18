"""Public Screen isolation, metadata integrity and vendor command translation."""

import gc
from unittest.mock import Mock
from weakref import ref

import numpy as np
import pytest
from PIL import Image

from mic3.scope import controller


class Screen:
    def screenshot(self):
        return np.zeros((220, 320, 3), dtype=np.uint8)


def test_session_ends_with_the_screen():
    screen = Screen()
    controller.get_session(screen).no_stage_inputs = True
    assert controller.get_session(screen).no_stage_inputs
    assert not controller.get_session(Screen()).no_stage_inputs
    session = ref(controller.get_session(screen))
    del screen
    gc.collect()
    assert session() is None


@pytest.mark.parametrize("ht,stage", [(None, (0, 0)), (200, None), (200, (float("nan"), 0)), (0, (1, 2))])
def test_store_image_never_guesses_metadata(monkeypatch, tmp_path, ht, stage):
    agent = controller.ScopeController()
    screen = Screen()
    monkeypatch.setattr(agent, "prepare_workspace", lambda *_: screen.screenshot())
    monkeypatch.setattr(controller, "read_all_from_screenshot", lambda *_: {"ht_kv": ht, "stage_um": stage})
    monkeypatch.setattr(agent, "read_stage_um", lambda *_: None)
    monkeypatch.setattr(agent, "_ask_claude_readouts", lambda *_: {})
    with pytest.raises(ValueError, match="HT"):
        agent.store_image(screen, {"instrument": "TEM"}, str(tmp_path))
    assert not list(tmp_path.iterdir())


def test_store_image_preserves_axis_sign_and_units(monkeypatch, tmp_path):
    agent = controller.ScopeController()
    screen = Screen()
    monkeypatch.setattr(agent, "prepare_workspace", lambda *_: screen.screenshot())
    monkeypatch.setattr(controller, "read_all_from_screenshot", lambda *_: {"ht_kv": 200, "stage_um": (-0.123, 0.456)})
    monkeypatch.setattr(agent, "_get_live_crop", lambda *_: (screen.screenshot(), []))
    path = agent.store_image(screen, {"instrument": "TEM"}, str(tmp_path))
    assert path == str(tmp_path / "scope_HT200kV_X-0.123um_Y0.456um.png")
    with Image.open(path) as image:
        image.verify()


def test_api_sequence_converts_metres_to_gui_units(monkeypatch):
    agent = controller.ScopeController()
    screen = Mock()
    for name in ("prepare_workspace", "_tem_shift_defocus_nm", "_tem_move_stage_um",
                 "_sem_set_wd_mm", "_sem_move_stage_mm", "acquire_image"):
        monkeypatch.setattr(agent, name, Mock())
    monkeypatch.setattr(agent, "read_stage_um", lambda *_: (0.5, 0.0))
    tem, sem = {"instrument": "TEM"}, {"instrument": "SEM"}
    agent.run_api_sequence(screen, tem, [
        "m.optics.defocus += -6.4e-07",
        "m.specimen.stage.relative_move(StagePosition(x=1.2e-06, y=-6e-07))",
        "m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 0.5)",
    ])
    agent._tem_shift_defocus_nm.assert_called_once_with(screen, tem, pytest.approx(-640))
    agent._tem_move_stage_um.assert_called_once_with(screen, tem, pytest.approx(1.7), pytest.approx(-0.6))
    agent.run_api_sequence(screen, sem, [
        'sem.Set("AP_WD", 0.005412)',
        "sem.MoveStage(0.0650147, 0.0649861, 0.0415, 0, 0, 0)",
        'sem.Grab(0, 0, 1024, 768, 0, "image.tif")',
    ])
    agent._sem_set_wd_mm.assert_called_once_with(screen, sem, pytest.approx(5.412), wait_after=1.6)
    agent._sem_move_stage_mm.assert_called_once_with(screen, sem, pytest.approx(65.0147), pytest.approx(64.9861))
    assert agent.acquire_image.call_count == 2
