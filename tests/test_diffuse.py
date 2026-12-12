import json

import numpy as np
import pytest
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter

from comettrace.background import BackgroundProducts, write_products
from comettrace.cli import main
from comettrace.diffuse import _filter, analyze_scales, analyze_diffuse
from comettrace.fitsio import sha256_file
from comettrace.vetting import MASK_SCHEMA


def field(with_source=False):
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[:512, :512]
    data = gaussian_filter(rng.normal(size=xx.shape), 1.) * 10
    if with_source:
        data += 5*np.exp(-((xx-256)**2+(yy-256)**2)/(2*8.**2))
    rms = np.full(xx.shape, 3.)
    mask = np.zeros(xx.shape, np.uint8)
    mask[(xx-256)**2+(yy-256)**2 <= 16**2] = 4
    return data, rms, mask


def test_masked_filter_constant():
    data = np.full((100, 100), 7.)
    rms = np.full_like(data, 2.)
    mask = np.zeros(data.shape, np.uint8)
    mask[49:52, 49:52] = 2
    data[49:52, 49:52] = 1e6
    response, noise, normalized, coverage, support = _filter(data, rms, mask, 4., .6)
    assert response[50, 50] == pytest.approx(7)
    assert noise[50, 50] == pytest.approx(2)
    assert normalized[50, 50] == pytest.approx(3.5)
    assert .6 < coverage[50, 50] < 1
    assert np.isnan(response[0, 0])


def test_diffuse_source():
    result, preview = analyze_scales(*field(True), x=256., y=256., scales=(4.,),
                                     search_radius=24., control_radius=245., render=True)
    row = result[0]
    assert row["forced"]["status"] == "ok"
    assert row["forced"]["empirical_score"] > 5
    assert row["peaks"]
    assert row["peaks"][0]["distance_from_prediction_px"] < 6
    assert preview is not None
    json.dumps(result, allow_nan=False)


def test_absent_source():
    result, _ = analyze_scales(*field(), x=256., y=256., scales=(4.,),
                               search_radius=24., control_radius=245., threshold=20)
    assert result[0]["forced"]["status"] == "ok"
    assert not result[0]["peaks"]


def test_source_mask_removes_compact_contamination():
    data, rms, mask = field()
    data[254:259, 254:259] = 1e6
    mask[254:259, 254:259] |= 2
    response, _, _, coverage, _ = _filter(data, rms, mask, 4., .6)
    assert abs(response[256, 256]) < 2
    assert coverage[256, 256] < 1


def test_missing_coverage():
    data, rms, mask = field(True)
    mask[240:273, 240:273] |= 1
    result, _ = analyze_scales(data, rms, mask, x=256., y=256., scales=(4.,),
                               search_radius=24., control_radius=245.)
    assert result[0]["forced"]["status"] == "insufficient_coverage"
    assert result[0]["forced"]["empirical_score"] is None


def test_insufficient_controls():
    data, rms, mask = field()
    mask[:] = 4
    result, _ = analyze_scales(data, rms, mask, x=256., y=256., scales=(4.,),
                               search_radius=24., control_radius=245.)
    assert result[0]["control_count"] == 0
    assert result[0]["forced"]["status"] == "insufficient_controls"
    assert not result[0]["peaks"]


def test_coverage_strata():
    data, rms, mask = field()
    mask[252:261, 255:258] |= 2
    result, _ = analyze_scales(data, rms, mask, x=256., y=256., scales=(4.,),
                               search_radius=24., control_radius=245.)
    forced = result[0]["forced"]
    assert forced["coverage_bin"] < 9
    assert forced["empirical_score"] is None
    assert forced["status"] == "insufficient_controls"


def test_invalid_parameters():
    with pytest.raises(ValueError, match="Minimum coverage"):
        analyze_scales(*field(), x=256., y=256., min_coverage=.1)
    with pytest.raises(ValueError, match="Control radius"):
        analyze_scales(*field(), x=256., y=256., control_radius=100.)


@pytest.fixture
def dataset(tmp_path):
    data, rms, mask = field(True)
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [10., 20.]
    wcs.wcs.crpix = [257., 257.]
    wcs.wcs.cdelt = [-.001, .001]
    wcs.wcs.radesys = "ICRS"
    maps = tmp_path/"maps.fits"
    digest = "a"*64
    write_products(maps, BackgroundProducts(np.zeros_like(data, dtype=np.float32),
                   data.astype(np.float32), rms.astype(np.float32), mask), wcs.to_header(), digest)
    source = {"schema_version": 1, "algorithm": {"name": "photutils_background2d_two_pass"},
              "mask_bits": MASK_SCHEMA, "targetname": "synthetic",
              "image": {"sha256": digest, "width": 512, "height": 512},
              "prediction": {"x_px": 256., "y_px": 256., "ra_deg": 10., "dec_deg": 20.,
                             "in_frame": True, "epoch_utc": "2026-01-01T00:00:00",
                             "epoch_status": "provisional_stack_epoch"},
              "flags": [], "products": {"fits": {"path": str(maps), "sha256": sha256_file(maps)}}}
    path = tmp_path/"background.json"
    path.write_text(json.dumps(source))
    return path, maps


def test_cli_and_provenance(dataset, tmp_path):
    path, maps = dataset
    output, preview = tmp_path/"d.json", tmp_path/"d.png"
    args = ["diffuse", "--background", str(path), "--scales", "4", "--search-radius", "24",
            "--control-radius", "245", "--output", str(output), "--preview", str(preview)]
    assert main(args) == 0
    report = json.loads(output.read_text())
    assert report["maps"]["sha256"] == sha256_file(maps)
    forced = report["scales"][0]["forced"]
    assert forced["x_px"] == 256 and forced["y_px"] == 256
    assert forced["empirical_score"] > 5
    assert forced["ra_deg"] == pytest.approx(10.)
    assert report["products"]["preview"]["sha256"] == sha256_file(preview)
    before = output.read_bytes()
    assert main(args) == 3
    assert output.read_bytes() == before


def test_hash_mismatch(dataset):
    path, maps = dataset
    with maps.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        analyze_diffuse(path)
