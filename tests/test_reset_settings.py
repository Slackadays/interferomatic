"""Tests for Reset to Default: applies factory settings only when idle."""

from __future__ import annotations

import dearpygui.dearpygui as dpg
import pytest

import main
from src import config


@pytest.fixture
def app(monkeypatch):
    dpg.create_context()
    original = main.ifm
    main.ifm = main.ifmstate()
    saved = []
    monkeypatch.setattr(
        main, "save_config", lambda data, quiet=False: saved.append(dict(data))
    )
    yield main, saved
    main.ifm = original
    dpg.destroy_context()


def test_file_dialogs_list_files_not_only_directories(app):
    """DPG hides files unless the dialog has at least one extension filter."""
    main_mod, _saved = app
    with dpg.window(tag="test_win"):
        dpg.add_file_dialog(
            tag="file_dialog",
            show=False,
            directory_selector=False,
        )
        dpg.add_file_dialog(
            tag="baseline_file_dialog",
            show=False,
            directory_selector=False,
        )
    main_mod._add_spectrum_file_dialog_filters("file_dialog")
    main_mod._add_spectrum_file_dialog_filters("baseline_file_dialog")
    for tag in ("file_dialog", "baseline_file_dialog"):
        children = dpg.get_item_children(tag)
        assert children, f"{tag} should have filter children"
        slots = [ids for ids in children.values() if ids]
        assert any(slots), f"{tag} is missing file-extension filters"


def test_path_from_file_dialog_recovers_csv_from_star_filter():
    app_data = {
        "current_filter": ".*",
        "current_path": "/home/gage/Desktop",
        "file_name": "blank.*",
        "file_path_name": "/home/gage/Desktop/blank.*",
        "selections": {
            "blank.csv": "/home/gage/Desktop/blank.csv",
        },
    }
    assert main._path_from_file_dialog(app_data) == "/home/gage/Desktop/blank.csv"


def test_path_from_file_dialog_strips_star_when_typing_a_new_name():
    app_data = {
        "current_filter": ".*",
        "current_path": "/home/gage/Desktop",
        "file_name": "new_avg.*",
        "file_path_name": "/home/gage/Desktop/new_avg.*",
        "selections": {
            "old.csv": "/home/gage/Desktop/old.csv",
        },
    }
    assert main._path_from_file_dialog(app_data) == "/home/gage/Desktop/new_avg"


def test_reset_is_listed_with_locked_settings():
    assert "reset_defaults_button" in main.SETTINGS_WIDGETS
    assert "load_baseline_button" in main.SETTINGS_WIDGETS
    assert "baseline_file_input" in main.SETTINGS_WIDGETS
    assert "reference_clock_checkbox" in main.SETTINGS_WIDGETS
    assert "scale_button" not in main.SETTINGS_WIDGETS
    assert "exit_button" not in main.SETTINGS_WIDGETS


def test_reset_noops_while_gathering(app):
    main_mod, saved = app
    main_mod.ifm.gathering = True
    main_mod.ifm.samplerate = 1_000
    main_mod.ifm.mode = main_mod.Mode.AVERAGE
    assert main_mod.reset_settings_to_defaults() is False
    assert main_mod.ifm.samplerate == 1_000
    assert main_mod.ifm.mode == main_mod.Mode.AVERAGE
    assert saved == []


def test_reset_applies_defaults_to_state_and_widgets(app):
    main_mod, saved = app
    main_mod.ifm.gathering = False
    main_mod.ifm.samplerate = 1_000
    main_mod.ifm.mode = main_mod.Mode.AVERAGE
    main_mod.ifm.channel2 = True
    main_mod.ifm.threshold = 0.1
    main_mod.ifm.input_range = 400
    main_mod.ifm.trigger_source = "External"
    main_mod.ifm.reference_clock = True
    main_mod.ifm.save_enabled = True
    main_mod.ifm.save_file = "/tmp/out.csv"
    main_mod.ifm.baseline_file = "/tmp/blank.csv"

    with dpg.window(tag="test_win"):
        dpg.add_combo(
            tag="mode_combo",
            items=list(main_mod.MODE_LABELS.values()),
            default_value="Average interferograms",
        )
        dpg.add_combo(
            tag="sample_rate_dropdown",
            items=list(main_mod.SAMPLERATE_LABELS.values()),
            default_value="1 kS/s",
        )
        dpg.add_checkbox(tag="channel2_checkbox", default_value=True)
        dpg.add_slider_float(tag="threshold_slider", default_value=0.1, max_value=1)
        dpg.add_combo(
            tag="input_range_dropdown",
            items=main_mod.INPUT_RANGE_COMBO_ITEMS,
            default_value="±200mV",
        )
        dpg.add_combo(
            tag="trigger_source_dropdown",
            items=list(main_mod.TRIGGER_SOURCE_ITEMS),
            default_value="External",
        )
        dpg.add_checkbox(tag="reference_clock_checkbox", default_value=True)
        dpg.add_checkbox(tag="save_enabled_checkbox", default_value=True)
        dpg.add_input_text(tag="save_file_input", default_value="/tmp/out.csv")
        dpg.add_button(tag="reset_defaults_button", label="Reset to Default")

    assert main_mod.reset_settings_to_defaults() is True

    defaults = config.default_ui_settings()
    assert main_mod.ifm.samplerate == defaults["samplerate"]
    assert main_mod.ifm.mode == main_mod.Mode.MONITOR
    assert main_mod.ifm.channel2 is False
    assert main_mod.ifm.threshold == defaults["threshold"]
    assert main_mod.ifm.input_range == defaults["input_range"]
    assert main_mod.ifm.trigger_source == defaults["trigger_source"]
    assert main_mod.ifm.reference_clock is defaults["reference_clock"]
    assert main_mod.ifm.save_enabled is False
    assert main_mod.ifm.save_file == ""
    assert main_mod.ifm.baseline_file == ""

    assert dpg.get_value("mode_combo") == "Monitor signal"
    assert dpg.get_value("sample_rate_dropdown") == "200 MS/s"
    assert dpg.get_value("channel2_checkbox") is False
    assert dpg.get_value("threshold_slider") == pytest.approx(defaults["threshold"])
    assert dpg.get_value("input_range_dropdown") == "±1V"
    assert dpg.get_value("trigger_source_dropdown") == "Channel 1"
    assert dpg.get_value("reference_clock_checkbox") is False
    assert dpg.get_value("save_enabled_checkbox") is False
    assert dpg.get_value("save_file_input") == ""

    assert saved and saved[0]["samplerate"] == defaults["samplerate"]
    assert saved[0]["mode"] == defaults["mode"]


def test_bulk_mode_hides_live_only_controls(app):
    """Collect Bulk Data does not use capture rate or averaged-spectrum save."""
    main_mod, _saved = app
    with dpg.window(tag="test_win"):
        dpg.add_group(tag="average_controls")
        dpg.add_group(tag="bulk_controls")
        dpg.add_group(tag="max_capture_rate_group")
        dpg.add_group(tag="save_enabled_group")
        dpg.add_group(tag="save_when_group")

    hidden = (
        "max_capture_rate_group",
        "save_enabled_group",
        "save_when_group",
    )
    for mode in (
        main_mod.Mode.MONITOR,
        main_mod.Mode.AVERAGE,
        main_mod.Mode.BASELINE,
    ):
        main_mod.ifm.mode = mode
        main_mod.update_mode_dependent_widgets()
        for tag in hidden:
            assert dpg.get_item_configuration(tag)["show"] is True

    main_mod.ifm.mode = main_mod.Mode.COLLECT
    main_mod.update_mode_dependent_widgets()
    for tag in hidden:
        assert dpg.get_item_configuration(tag)["show"] is False
    assert dpg.get_item_configuration("bulk_controls")["show"] is True
    assert dpg.get_item_configuration("average_controls")["show"] is False


def test_save_format_dropdown_follows_the_mode(app):
    main_mod, saved = app
    main_mod.ifm.mode = main_mod.Mode.AVERAGE
    main_mod.ifm.save_format = config.SAVE_FORMAT_CSV_WN
    main_mod.ifm.bulk_save_format = config.BULK_SAVE_FORMAT_RAW
    with dpg.window(tag="test_win"):
        dpg.add_combo(
            tag="save_format_combo",
            items=list(config.SAVE_FORMAT_ITEMS),
            default_value=config.SAVE_FORMAT_CSV_NM,
        )
        dpg.add_text("spectrum tip", tag="save_format_tooltip_text")
        dpg.add_text("spectrum file", tag="save_file_tooltip_text")

    main_mod.ifm.mode = main_mod.Mode.COLLECT
    main_mod.ifm.bulk_save_format = config.BULK_SAVE_FORMAT_CSV
    main_mod.update_save_format_widgets()
    items = dpg.get_item_configuration("save_format_combo")["items"]
    assert items == list(config.BULK_SAVE_FORMAT_ITEMS)
    assert dpg.get_value("save_format_combo") == config.BULK_SAVE_FORMAT_CSV
    tip = dpg.get_value("save_format_tooltip_text")
    assert "starting at 0" in tip
    assert "volts" in tip
    assert "nm, amplitude" not in tip

    main_mod.save_format_callback(None, config.BULK_SAVE_FORMAT_RAW)
    assert main_mod.ifm.bulk_save_format == config.BULK_SAVE_FORMAT_RAW
    assert main_mod.ifm.save_format == config.SAVE_FORMAT_CSV_WN
    assert saved[-1] == {"bulk_save_format": config.BULK_SAVE_FORMAT_RAW}

    main_mod.ifm.mode = main_mod.Mode.AVERAGE
    main_mod.update_save_format_widgets()
    items = dpg.get_item_configuration("save_format_combo")["items"]
    assert config.SAVE_FORMAT_CSV_NM in items
    assert config.BULK_SAVE_FORMAT_CSV not in items
    assert dpg.get_value("save_format_combo") == config.SAVE_FORMAT_CSV_WN
    assert "wavelength" in dpg.get_value("save_format_tooltip_text")

    main_mod.save_format_callback(None, config.SAVE_FORMAT_BINARY)
    assert main_mod.ifm.save_format == config.SAVE_FORMAT_BINARY
    assert main_mod.ifm.bulk_save_format == config.BULK_SAVE_FORMAT_RAW
    assert saved[-1] == {"save_format": config.SAVE_FORMAT_BINARY}


def test_collect_until_cannot_be_negative(app):
    main_mod, saved = app
    with dpg.window(tag="test_win"):
        main_mod.add_bulk_limit_input(4)
    cfg = dpg.get_item_configuration("bulk_limit_input")
    assert cfg["min_value"] == 1
    assert cfg["min_clamped"] is True
    assert dpg.get_value("bulk_limit_input") == 4

    main_mod.bulk_limit_callback("bulk_limit_input", -6)
    assert main_mod.ifm.bulk_limit == 1
    assert dpg.get_value("bulk_limit_input") == 1
    assert saved[-1] == {"bulk_limit": 1}

    main_mod.bulk_limit_callback("bulk_limit_input", 0)
    assert main_mod.ifm.bulk_limit == 1
    assert dpg.get_value("bulk_limit_input") == 1

    main_mod.bulk_limit_callback("bulk_limit_input", 9)
    assert main_mod.ifm.bulk_limit == 9
    assert dpg.get_value("bulk_limit_input") == 9

    dpg.set_value("bulk_limit_input", -2)
    main_mod.save_ui_settings_from_widgets()
    assert dpg.get_value("bulk_limit_input") == 1
    assert saved[-1]["bulk_limit"] == 1
    assert main_mod._current_bulk_limit() == 1


def test_reset_button_is_disabled_with_other_settings(app):
    main_mod, _saved = app
    with dpg.window(tag="test_win"):
        dpg.add_button(tag="reset_defaults_button", label="Reset to Default")
        dpg.add_combo(tag="mode_combo", items=["Monitor signal"])
    main_mod.set_settings_enabled(False)
    assert not dpg.is_item_enabled("reset_defaults_button")
    assert not dpg.is_item_enabled("mode_combo")
    main_mod.set_settings_enabled(True)
    assert dpg.is_item_enabled("reset_defaults_button")
    assert dpg.is_item_enabled("mode_combo")
