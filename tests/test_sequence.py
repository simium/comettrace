import json

import pytest

from comettrace.cli import main
from comettrace.sequence import analyze_sequence


def record(i, start, midpoint, duration=20, *, stacked=False):
    return {"path": f"image{i}.fit", "sha256": f"{i:064x}", "hdu_index": 0,
            "shape": [3, 32, 32] if stacked else [32, 32],
            "timing": {"observation_type": "stacked" if stacked else "single",
                       "date_obs": start, "date_exp": None, "timesys": None,
                       "effective_epoch_utc": midpoint, "exposure_s": duration,
                       "total_exposure_s": 40 if stacked else duration,
                       "stack_count": 2 if stacked else None,
                       "flags": ["assumed_utc", "assumed_date_obs_is_exposure_start"]}}


def report():
    return {"schema_version": 1, "errors": [], "observations": [
        record(2, "2026-01-01T00:00:40", "2026-01-01T00:00:50"),
        record(3, "2026-01-01T00:00:40", None, stacked=True),
        record(1, "2026-01-01T00:00:00", "2026-01-01T00:00:10")]}


def test_consistent_not_confirmed():
    result = analyze_sequence(report())
    assert result["frame_count"] == 2
    assert result["integrated_exposure_s"] == 40
    assert result["nominal_span_s"] == pytest.approx(60)
    assert result["median_start_cadence_s"] == pytest.approx(40)
    assert result["long_interval_count"] == 1
    assert result["frames"][0]["path"] == "image1.fit"
    assert result["stack"]["membership_status"] == "consistent_unconfirmed"
    assert result["stack"]["candidate_effective_epoch_utc"] == "2026-01-01T00:00:30.000000"
    assert result["stack"]["effective_epoch_utc"] is None
    assert result["stack"]["epoch_uncertainty_s"] is None


def test_unequal_exposure_weights():
    r = report()
    r["observations"].pop(1)
    r["observations"][0]["timing"].update(exposure_s=10, total_exposure_s=10,
                                         effective_epoch_utc="2026-01-01T00:00:45")
    result = analyze_sequence(r)
    assert result["exposure_weighted_mean_epoch_utc"] == "2026-01-01T00:00:21.666667"
    assert result["stack"] is None


def test_mismatched_count():
    r = report()
    r["observations"][1]["timing"]["stack_count"] = 3
    stack = analyze_sequence(r)["stack"]
    assert stack["membership_status"] == "inconclusive"
    assert stack["candidate_effective_epoch_utc"] is None
    assert "frame_count_mismatch" in stack["issues"]


def test_duplicate_content():
    r = report()
    r["observations"].append(r["observations"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        analyze_sequence(r)


def test_partial_report():
    r = report()
    r["errors"] = [{"path": "bad.fit"}]
    with pytest.raises(ValueError, match="errors"):
        analyze_sequence(r)


def test_missing_time_scale():
    r = report()
    r["observations"][0]["timing"]["flags"] = []
    with pytest.raises(ValueError, match="time scale"):
        analyze_sequence(r)


def test_multiple_stacks():
    r = report()
    r["observations"].append(record(4, "2026-01-01T00:00:40", None, stacked=True))
    with pytest.raises(ValueError, match="multiple stacks"):
        analyze_sequence(r)


def test_overlap():
    r = report()
    r["observations"][2]["timing"]["exposure_s"] = 50
    result = analyze_sequence(r)
    assert result["nominal_duty_cycle"] is None
    assert result["stack"]["candidate_effective_epoch_utc"] is None


def test_cli(tmp_path, capsys):
    source = tmp_path / "inspection.json"
    target = tmp_path / "sequence.json"
    source.write_text(json.dumps(report()))
    assert main(["sequence", str(source), "--output", str(target)]) == 0
    data = json.loads(target.read_text())
    assert len(data["source_inspection_sha256"]) == 64
    assert data["sequence"]["frame_count"] == 2
    assert main(["sequence", str(source), "--output", str(target)]) == 3
    assert main(["sequence", str(source)]) == 0
    assert json.loads(capsys.readouterr().out)["sequence"]["frame_count"] == 2


@pytest.mark.parametrize("stamp,relationship", [
    ("2026-01-01T00:00:40", "last_frame_start"),
    ("2026-01-01T00:00:00", "first_frame_start"),
    ("2026-01-01T00:01:00", "last_frame_nominal_end"),
    ("2026-01-01T00:01:00.300000", "last_frame_recorded_date_exp"),
    ("2026-01-01T00:01:20.050000", "next_cadence_compatible"),
    ("2026-01-01T00:01:13", "unclassified"),
    (None, "unknown"),
])
def test_stack_timestamp_relationship(stamp, relationship):
    r = report()
    r["observations"][0]["timing"]["date_exp"] = "2026-01-01T00:01:00.300000"
    r["observations"][1]["timing"]["date_obs"] = stamp
    stack = analyze_sequence(r)["stack"]
    diagnostics = stack["timestamp_diagnostics"]
    assert diagnostics["relationship"] == relationship
    assert diagnostics["cadence_match_tolerance_s"] == 0.1
    assert stack["effective_epoch_utc"] is None
    if relationship != "last_frame_start":
        assert stack["membership_status"] == "inconclusive"
        assert stack["candidate_effective_epoch_utc"] is None


def test_small_overlap_still_inconclusive():
    r = report()
    r["observations"][2]["timing"]["exposure_s"] = 40.040501
    r["observations"][2]["timing"]["date_exp"] = "2026-01-01T00:00:40.300000"
    result = analyze_sequence(r)
    assert result["nominal_overlap_count"] == 1
    detail = result["nominal_overlaps"][0]
    assert detail["nominal_overlap_s"] == pytest.approx(0.040501)
    assert detail["recorded_date_exp_overlap_s"] == pytest.approx(0.3)
    assert result["stack"]["membership_status"] == "inconclusive"
    assert result["nominal_duty_cycle"] is None
