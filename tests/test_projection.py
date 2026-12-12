import json
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image

from comettrace.astrometry.projection import project_report, project_point, stretch
from comettrace.cli import main
from comettrace.fitsio import sha256_file


@pytest.fixture
def dataset(tmp_path):
    header = fits.Header()
    for key, value in {"CTYPE1": "RA---TAN-SIP", "CTYPE2": "DEC--TAN-SIP",
                       "CRVAL1": 10., "CRVAL2": 20., "CRPIX1": 40., "CRPIX2": 30.,
                       "CD1_1": -.001, "CD1_2": 0., "CD2_1": 0., "CD2_2": .001,
                       "RADESYS": "ICRS", "A_ORDER": 2, "B_ORDER": 2,
                       "A_2_0": 1e-5, "B_0_2": -1e-5}.items():
        header[key] = value
    path = tmp_path / "stack.fit"
    data = np.arange(3*60*80, dtype=np.uint16).reshape(3, 60, 80)
    fits.writeto(path, data, header)
    wcs = WCS(header)
    sky = wcs.pixel_to_world(45., 35.)
    row = {"kind": "stack", "targetname": "Synthetic comet", "path": str(path),
           "sha256": sha256_file(path), "epoch_utc": "2026-01-01T00:00:00",
           "epoch_status": "provisional_stack_epoch",
           "ra_deg": sky.ra.deg, "dec_deg": sky.dec.deg}
    frame = dict(row, kind="frame", epoch_status="derived_frame_epoch",
                 epoch_utc="2025-12-31T23:59:50")
    report = {"schema_version": 1, "coordinate_type": "topocentric_astrometric_ICRF",
              "predictions": [frame, row], "flags": ["assumed_utc"]}
    eph = tmp_path / "ephemeris.json"
    eph.write_text(json.dumps(report))
    return eph, path, report, header


def test_sip_projection_and_readonly(dataset):
    eph, path, _, _ = dataset
    before = sha256_file(path)
    report, full, roi = project_report(eph, roi_radius=10)
    assert report["prediction"]["x_px"] == pytest.approx(45, abs=1e-4)
    assert report["prediction"]["y_px"] == pytest.approx(35, abs=1e-4)
    assert report["prediction"]["in_frame"]
    assert report["wcs"]["status"] == "unverified"
    assert report["wcs"]["has_sip"]
    assert report["image"]["preview_layout"] == "equal_weight_planar_mean"
    assert full.size == (80, 60)
    assert roi.size == (21, 21)
    assert report["roi"]["x0"] == 35
    assert report["roi"]["y0"] == 25
    assert report["roi"]["predicted_x_in_roi"] == pytest.approx(10, abs=1e-4)
    assert sha256_file(path) == before
    assert "assumed_utc" in report["flags"]
    json.dumps(report, allow_nan=False)


def test_hash_mismatch(dataset):
    eph, path, _, _ = dataset
    with path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        project_report(eph)


def test_outside_and_clipped_roi(dataset):
    eph, _, source, header = dataset
    row = source["predictions"][-1]
    wcs = WCS(header)
    for x, y, inside in ((2, 3, True), (100, 30, False)):
        sky = wcs.pixel_to_world(x, y)
        row.update(ra_deg=sky.ra.deg, dec_deg=sky.dec.deg)
        eph.write_text(json.dumps(source))
        report, _, roi = project_report(eph, roi_radius=10)
        assert report["prediction"]["in_frame"] == inside
        if inside:
            assert report["roi"]["clipped"]
            assert roi.size == (13, 14)
        else:
            assert report["roi"] is None and roi is None


def test_missing_wcs(dataset):
    eph, path, source, _ = dataset
    fits.writeto(path, np.ones((60, 80)), overwrite=True)
    source["predictions"][-1]["sha256"] = sha256_file(path)
    eph.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="WCS"):
        project_report(eph)


def test_coordinate_guard(dataset):
    eph, _, source, _ = dataset
    source["coordinate_type"] = "apparent"
    eph.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="coordinate type"):
        project_report(eph)


def test_stretch_invalid():
    plane = np.array([[0., 1.], [2., np.nan]], dtype=np.float32)
    pixels, meta = stretch(plane, 0, 100, 0)
    assert pixels.tolist() == [[0, 128], [255, 0]]
    assert meta["invalid_pixels"] == 1
    with pytest.raises(ValueError, match="Degenerate"):
        stretch(np.ones((4, 4)), 0, 100, 0)


def test_cli_products_no_overwrite(dataset, tmp_path):
    eph, _, _, _ = dataset
    output, overlay, roi = (tmp_path / name for name in ("p.json", "p.png", "roi.png"))
    args = ["project", "--ephemeris", str(eph), "--output", str(output),
            "--overlay", str(overlay), "--roi", str(roi), "--roi-radius", "10"]
    assert main(args) == 0
    assert json.loads(output.read_text())["products"]["roi"] == str(roi)
    with Image.open(overlay) as image:
        assert image.size == (80, 60)
    with Image.open(roi) as image:
        assert image.size == (21, 21)
    before = output.read_bytes()
    assert main(args) == 3
    assert output.read_bytes() == before


def test_override_relocated_image(dataset, tmp_path):
    eph, path, _, _ = dataset
    moved = tmp_path / "relocated.fit"
    path.rename(moved)
    report, full, roi = project_report(eph, image_path=moved, render=False)
    assert report["image"]["path"] == str(moved)
    assert full is None and roi is None
