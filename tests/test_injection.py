import json

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from comettrace.injection import (gaussian_patch, trial_positions, recovery_outcome,
                                  summarize_trials, run_experiment, analyze_injection)
from comettrace.cli import main
from comettrace.fitsio import sha256_file
from comettrace.vetting import MASK_SCHEMA


def test_profile_patch():
    region, patch = gaussian_patch((256, 256), 128., 128., "diffuse", 5.)
    assert patch.max() == pytest.approx(5.)
    assert patch.sum() == pytest.approx(2*np.pi*64*5, rel=.002)
    assert np.all(patch >= 0)
    with pytest.raises(ValueError, match="outside"):
        gaussian_patch((256, 256), 2., 2., "elongated", 5.)


def test_deterministic_positions():
    a = trial_positions(128, 128, 5, 42, 48)
    assert a == trial_positions(128, 128, 5, 42, 48)
    assert a[0] == (128., 128.)
    assert all(np.hypot(x-128, y-128) <= 48 for x, y in a)


def evidence(peaks=(), scales=(1.,), truncated=False):
    return {"peaks": [{"distance_px": x, "score": 8., "sigma_px": 1.} for x in peaks],
            "available_scales": list(scales), "truncated": truncated}


@pytest.mark.parametrize("before,after,expected", [
    (evidence(), evidence((1.,)), "recovered"),
    (evidence(), evidence((9.,)), "not_recovered"),
    (evidence((1.,)), evidence((1.,)), "baseline_confused"),
    (evidence(), evidence((1.,), scales=()), "indeterminate"),
    (evidence(truncated=True), evidence((1.,)), "indeterminate"),
])
def test_outcome(before, after, expected):
    assert recovery_outcome(before, after, 3.)["status"] == expected


def test_summary_denominator():
    rows = [{"profile": "compact", "peak_rms": 2., "outcome": {"status": status}}
            for status in ("recovered", "not_recovered", "baseline_confused", "indeterminate")]
    summary = summarize_trials(rows)[0]
    assert summary["evaluable_trials"] == 2
    assert summary["total_trials"] == 4
    assert summary["conditional_recovery_fraction"] == .5


def test_paired_compact_recovery():
    rng = np.random.default_rng(42)
    plane = (1000+rng.normal(0, 5, (256, 256))).astype(np.float32)
    before = plane.copy()
    baseline, rows = run_experiment(
        plane, np.zeros(plane.shape, bool), x=128., y=128.,
        background_options={"box_size": 32, "filter_size": 1},
        profiles=("compact",), amplitudes=(20.,), trials=1, compact_control_radius=115.)
    assert len(baseline) == len(rows) == 1
    assert rows[0]["outcome"]["status"] == "recovered"
    assert rows[0]["paired_residual_retention"] == pytest.approx(1., abs=.15)
    assert np.array_equal(plane, before)
    json.dumps(rows, allow_nan=False)


@pytest.fixture
def dataset(tmp_path):
    rng = np.random.default_rng(42)
    plane = (1000+rng.normal(0, 5, (256, 256))).astype(np.float32)
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [10., 20.]
    wcs.wcs.crpix = [129., 129.]
    wcs.wcs.cdelt = [-.001, .001]
    wcs.wcs.radesys = "ICRS"
    image = tmp_path/"original.fit"
    fits.writeto(image, plane, wcs.to_header())
    report = {"schema_version": 1, "mask_bits": MASK_SCHEMA,
              "algorithm": {"name": "photutils_background2d_two_pass",
                            "box_size_px": 32, "filter_size_boxes": 1,
                            "source_threshold_sigma": 5., "source_dilation_iterations": 3,
                            "target_protection_radius_px": 16},
              "image": {"path": str(image), "sha256": sha256_file(image), "hdu_index": 0,
                        "shape": [256, 256], "height": 256, "width": 256, "analysis_layout": "mono"},
              "prediction": {"x_px": 128., "y_px": 128., "ra_deg": 10., "dec_deg": 20.,
                             "in_frame": True, "epoch_utc": "2026-01-01T00:00:00",
                             "epoch_status": "provisional_stack_epoch"},
              "targetname": "synthetic", "flags": []}
    background = tmp_path/"background.json"
    background.write_text(json.dumps(report))
    return background, image


def test_cli_readonly_and_exclusive(dataset, tmp_path):
    background, image = dataset
    before = sha256_file(image)
    output = tmp_path/"injection.json"
    args = ["inject", "--background", str(background), "--profiles", "compact",
            "--peak-rms", "20", "--trials", "1", "--compact-control-radius", "115",
            "--output", str(output)]
    assert main(args) == 0
    report = json.loads(output.read_text())
    assert report["image"]["sha256"] == sha256_file(image) == before
    assert report["summary"][0]["recovered"] == 1
    original = output.read_bytes()
    assert main(args) == 3
    assert output.read_bytes() == original


def test_hash_mismatch(dataset):
    background, image = dataset
    with image.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        analyze_injection(background)


def test_invalid_options():
    with pytest.raises(ValueError, match="Trials"):
        run_experiment(np.zeros((256,256)), np.zeros((256,256), bool),
                       x=128, y=128, background_options={}, trials=0)
