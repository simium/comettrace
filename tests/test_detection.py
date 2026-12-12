import json

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter

from comettrace.background import BackgroundProducts, write_products
from comettrace.detection import detect_sources, analyze_detection
from comettrace.cli import main
from comettrace.fitsio import sha256_file


def field(with_source=True):
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[:512, :512]
    residual = gaussian_filter(rng.normal(size=xx.shape), 1.) * 10
    if with_source:
        residual += 30*np.exp(-((xx-261)**2+(yy-254)**2)/(2*2.**2))
    rms = np.full(xx.shape, 3.)
    mask = np.zeros(xx.shape, dtype=np.uint8)
    mask[(xx-256)**2+(yy-256)**2 <= 16**2] = 4
    return residual, rms, mask


def test_compact_source_preserved_in_target_mask():
    data = field()
    result = detect_sources(*data, x=256, y=256, search_radius=32,
                            control_radius=230, scales=(1., 2.), threshold=5)
    assert result["status"] == "candidates_found"
    candidate = result["candidates"][0]
    assert candidate["x_px"] == pytest.approx(261, abs=1)
    assert candidate["y_px"] == pytest.approx(254, abs=1)
    assert candidate["classification"] == "unidentified_image_source"
    assert result["forced_apertures"][1]["sum_residual"] is not None
    json.dumps(result, allow_nan=False)


def test_absent_source():
    result = detect_sources(*field(False), x=256, y=256, search_radius=24,
                            control_radius=230, scales=(1., 2.), threshold=10)
    assert result["status"] == "no_candidates_above_threshold"
    assert not result["candidates"]


def test_insufficient_controls():
    residual, rms, mask = field()
    mask[:] = 2
    result = detect_sources(residual, rms, mask, x=256, y=256, search_radius=32,
                            control_radius=230, scales=(1., 2.))
    assert result["status"] == "insufficient_calibration"
    assert not result["candidates"]
    assert result["forced_apertures"][0]["empirical_score"] is None


def test_invalid_pixels_block_peak():
    residual, rms, mask = field(False)
    residual[256, 256] = 1e6
    mask[256, 256] = 1
    result = detect_sources(residual, rms, mask, x=256, y=256, search_radius=24,
                            control_radius=230, scales=(1.,), threshold=10)
    assert not result["candidates"]
    assert not result["all_scales_fully_searchable"]
    assert result["forced_apertures"][0]["sum_residual"] is None


def test_edge_partial_search():
    result = detect_sources(*field(False), x=4, y=256, search_radius=24,
                            control_radius=230, scales=(1.,), threshold=10)
    assert not result["all_scales_fully_searchable"]
    assert result["forced_apertures"][3]["sum_residual"] is None


def test_diffuse_source():
    residual, rms, mask = field(False)
    yy, xx = np.mgrid[:512, :512]
    residual += 5*np.exp(-((xx-256)**2+(yy-256)**2)/(2*5.**2))
    result = detect_sources(residual, rms, mask, x=256, y=256, search_radius=24,
                            control_radius=245, scales=(1., 2., 4.), threshold=5)
    assert result["candidates"]
    assert result["candidates"][0]["distance_from_prediction_px"] < 5


@pytest.fixture
def dataset(tmp_path):
    residual, rms, mask = field()
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [10., 20.]
    wcs.wcs.crpix = [257., 257.]
    wcs.wcs.cdelt = [-.001, .001]
    wcs.wcs.radesys = "ICRS"
    maps = tmp_path / "maps.fits"
    digest = "a"*64
    write_products(maps, BackgroundProducts(np.zeros_like(residual, dtype=np.float32),
                   residual.astype(np.float32), rms.astype(np.float32), mask), wcs.to_header(), digest)
    source = {"schema_version": 1, "algorithm": {"name": "photutils_background2d_two_pass"},
              "mask_bits": {"invalid_or_unsigned_max": 1, "source_estimation_exclusion": 2,
                            "target_estimation_exclusion": 4, "invalid_rms": 8},
              "image": {"sha256": digest, "width": 512, "height": 512},
              "prediction": {"x_px": 256., "y_px": 256., "ra_deg": 10., "dec_deg": 20.,
                             "in_frame": True, "epoch_utc": "2026-01-01T00:00:00",
                             "epoch_status": "provisional_stack_epoch"},
              "targetname": "synthetic", "flags": ["assumed_utc"],
              "products": {"fits": {"path": str(maps), "sha256": sha256_file(maps)}}}
    report = tmp_path / "background.json"
    report.write_text(json.dumps(source))
    return report, maps, source


def test_cli_and_provenance(dataset, tmp_path):
    report, maps, source = dataset
    output = tmp_path / "d.json"
    overlay = tmp_path / "d.png"
    args = ["detect", "--background", str(report), "--search-radius", "32",
            "--control-radius", "230", "--scales", "1", "2",
            "--output", str(output), "--overlay", str(overlay)]
    assert main(args) == 0
    data = json.loads(output.read_text())
    assert data["maps"]["sha256"] == sha256_file(maps)
    assert data["candidates"][0]["separation_arcsec"] > 0
    assert "assumed_utc" in data["flags"]
    before = output.read_bytes()
    assert main(args) == 3
    assert output.read_bytes() == before


def test_hash_mismatch(dataset):
    report, maps, _ = dataset
    with maps.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        analyze_detection(report)


def test_missing_product(dataset):
    report, _, source = dataset
    source["products"] = {}
    report.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="FITS product"):
        analyze_detection(report)


def test_bad_parameters():
    with pytest.raises(ValueError, match="Control radius"):
        detect_sources(*field(), x=256, y=256, search_radius=64, control_radius=70)
