import json

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image

from comettrace.background import (INVALID, SOURCE, TARGET, analysis_plane,
                                   model_background, analyze_background)
from comettrace.cli import main
from comettrace.fitsio import sha256_file


def synthetic():
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[:256, :256]
    truth = 1000 + 0.25*xx + 0.4*yy
    image = truth + rng.normal(0, 5, truth.shape)
    image += 400*np.exp(-((xx-70)**2+(yy-70)**2)/8)
    image += 80*np.exp(-((xx-128)**2+(yy-128)**2)/18)
    return image.astype(np.float32), truth


def test_gradient_source_and_target_preservation():
    plane, truth = synthetic()
    products = model_background(plane, np.zeros(plane.shape, bool),
                                x=128, y=128, box_size=32, filter_size=1)
    central = np.s_[32:-32, 32:-32]
    assert np.median(np.abs(products.background[central]-truth[central])) < 2
    assert 3 < np.median(products.rms[central]) < 7
    assert products.mask[70, 70] & SOURCE
    assert products.mask[128, 128] & TARGET
    assert products.residual[70, 70] > 350
    assert products.residual[128, 128] > 60


def test_invalid_and_planar_mean():
    data = np.full((3, 16, 16), 100, dtype=np.uint16)
    data[1] = 200
    data[2] = 300
    data[0, 3, 4] = 65535
    plane, invalid, layout = analysis_plane(data, fits.Header())
    assert plane[0, 0] == 200
    assert invalid[3, 4] and np.isnan(plane[3, 4])
    assert layout == "equal_weight_planar_mean"
    header = fits.Header({"BAYERPAT": "GRBG"})
    with pytest.raises(ValueError, match="Bayer"):
        analysis_plane(data[0], header)


def test_invalid_retained_in_mask():
    plane, _ = synthetic()
    plane[50, 50] = np.nan
    p = model_background(plane, np.zeros(plane.shape, bool), x=128, y=128,
                         box_size=32, filter_size=1)
    assert p.mask[50, 50] & INVALID
    assert np.isnan(p.residual[50, 50]) and np.isnan(p.rms[50, 50])


@pytest.mark.parametrize("kwargs", [{"box_size": 4}, {"filter_size": 2},
                                     {"source_sigma": -1}, {"protect_radius": 0}])
def test_bad_parameters(kwargs):
    plane, _ = synthetic()
    options = dict(x=128, y=128, box_size=32, filter_size=1)
    options.update(kwargs)
    with pytest.raises(ValueError):
        model_background(plane, np.zeros(plane.shape, bool), **options)


@pytest.fixture
def dataset(tmp_path):
    plane, _ = synthetic()
    header = fits.Header({"CTYPE1": "RA---TAN-SIP", "CTYPE2": "DEC--TAN-SIP",
                          "CRVAL1": 10., "CRVAL2": 20., "CRPIX1": 129., "CRPIX2": 129.,
                          "CD1_1": -.001, "CD1_2": 0., "CD2_1": 0., "CD2_2": .001,
                          "RADESYS": "ICRS", "A_ORDER": 2, "B_ORDER": 2,
                          "A_2_0": 1e-5, "B_0_2": -1e-5, "BUNIT": "adu"})
    path = tmp_path / "stack.fit"
    fits.writeto(path, plane, header)
    projection = tmp_path / "projection.json"
    source = {"schema_version": 1, "coordinate_type": "topocentric_astrometric_ICRF",
              "pixel_convention": "zero_based_x_y_array_y_x_png_top_left",
              "image": {"path": str(path), "sha256": sha256_file(path), "hdu_index": 0,
                        "shape": [256, 256], "width": 256, "height": 256},
              "wcs": {"status": "unverified"}, "targetname": "synthetic",
              "prediction": {"in_frame": True, "x_px": 128., "y_px": 128.,
                             "ra_deg": 10., "dec_deg": 20.,
                             "epoch_utc": "2026-01-01T00:00:00",
                             "epoch_status": "provisional_stack_epoch"},
              "flags": ["assumed_utc"]}
    projection.write_text(json.dumps(source))
    return projection, path, source


def test_report_and_products(dataset, tmp_path):
    projection, path, source = dataset
    output = tmp_path / "b.json"
    maps = tmp_path / "b.fits"
    preview = tmp_path / "b.png"
    args = ["background", "--projection", str(projection), "--box-size", "32",
            "--filter-size", "1", "--output", str(output), "--products", str(maps),
            "--preview", str(preview)]
    assert main(args) == 0
    report = json.loads(output.read_text())
    assert report["image"]["sha256"] == sha256_file(path) == source["image"]["sha256"]
    assert report["products"]["fits"]["sha256"] == sha256_file(maps)
    assert report["mask_counts"]["target"] > 0
    assert "assumed_utc" in report["flags"]
    with fits.open(maps, checksum=True) as hdul:
        assert [h.name for h in hdul] == ["PRIMARY", "BACKGROUND", "RESIDUAL", "RMS", "MASK"]
        assert hdul["RESIDUAL"].data.shape == (256, 256)
        assert hdul["RESIDUAL"].data.dtype.kind == "f"
        assert WCS(hdul["RESIDUAL"].header).sip is not None
        assert hdul["MASK"].data.dtype == np.uint8
        assert hdul["RESIDUAL"].header["BUNIT"] == "adu"
    with Image.open(preview) as image:
        assert image.size == (256, 256)
    assert main(args) == 3


def test_mismatched_hash_and_coordinates(dataset):
    projection, path, source = dataset
    source["prediction"]["x_px"] = 130
    projection.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="coordinates"):
        analyze_background(projection, box_size=32)
    with path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        analyze_background(projection, box_size=32)


def test_write_products_exclusive(tmp_path):
    from comettrace.background import BackgroundProducts, write_products

    path = tmp_path / "maps.fits"
    plane = np.ones((16, 16), dtype=np.float32)
    products = BackgroundProducts(plane, plane, plane, np.zeros(plane.shape, dtype=np.uint8))
    write_products(path, products, fits.Header(), "a"*64)
    before = path.read_bytes()
    with fits.open(path, checksum=True) as hdul:
        assert hdul["RESIDUAL"].data.shape == (16, 16)
    with pytest.raises(FileExistsError):
        write_products(path, products, fits.Header(), "b"*64)
    assert path.read_bytes() == before
    link = tmp_path / "dangling.fits"
    missing = tmp_path / "missing.fits"
    link.symlink_to(missing)
    with pytest.raises(FileExistsError):
        write_products(link, products, fits.Header(), "b"*64)
    assert not missing.exists()
