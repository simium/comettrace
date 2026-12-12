import json

import numpy as np
import pytest
from astropy.wcs import WCS
from astropy.wcs.utils import pixel_to_skycoord, skycoord_to_pixel
from scipy.ndimage import gaussian_filter

from comettrace.background import BackgroundProducts, write_products
from comettrace.cli import main
from comettrace.fitsio import sha256_file
from comettrace.vetting import MASK_SCHEMA, analyze_vetting, morphology, reference_evidence


def field(*sources):
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[:512, :512]
    data = gaussian_filter(rng.normal(size=xx.shape), 1.) * 10
    for x, y in sources:
        data += 50*np.exp(-((xx-x)**2+(yy-y)**2)/2)
    return data, np.full(xx.shape, 3.), np.zeros(xx.shape, np.uint8)


def inspect(*sources, **kwargs):
    opts = dict(x=256., y=256., control_radius=230.)
    opts.update(kwargs)
    return reference_evidence(*field(*sources), **opts)


def test_stationary_reference():
    result = inspect((257, 256))
    assert result["classification"] == "stationary_source_compatible"
    assert result["match_count"] == 1
    assert result["matches"][0]["distance_px"] < 2
    assert result["matches"][0]["morphology"]["status"] == "ok"


def test_no_counterpart():
    assert inspect(threshold=10)["classification"] == "no_reference_counterpart"


def test_reference_target_ambiguity():
    assert inspect((257, 256), reference_target_nearby=True)["classification"] == "ambiguous_match"


def test_multiple_counterparts():
    result = inspect((252, 256), (260, 256), match_radius=6.)
    assert result["classification"] == "ambiguous_match"
    assert result["match_count"] == 2


def test_invalid_and_insufficient():
    data, rms, mask = field()
    mask[:] = 2
    result = reference_evidence(data, rms, mask, x=256., y=256., control_radius=230.)
    assert result["classification"] == "insufficient_reference_sensitivity"
    mask[:] = 0
    mask[256, 256] = 1
    result = reference_evidence(data, rms, mask, x=256., y=256., control_radius=230., threshold=10)
    assert result["classification"] == "insufficient_reference_sensitivity"
    assert not result["complete_match_coverage"]


def test_morphology():
    yy, xx = np.mgrid[:31, :31]
    data = np.exp(-((xx-15)**2+(yy-15)**2)/2)
    result = morphology(data, np.ones(data.shape, bool), 15., 15.)
    assert result["axis_ratio"] == pytest.approx(1)
    assert result["moment_sigma_major_px"] == pytest.approx(1, abs=.01)
    assert morphology(data, np.ones(data.shape, bool), 1., 1.)["status"] == "incomplete_aperture"


def make_wcs(crpix, angle=0):
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [10., 20.]
    wcs.wcs.crpix = crpix
    a = np.deg2rad(angle)
    wcs.wcs.cd = .001*np.array([[-np.cos(a), np.sin(a)], [np.sin(a), np.cos(a)]])
    wcs.wcs.radesys = "ICRS"
    return wcs


def point(wcs, x, y, epoch):
    sky = pixel_to_skycoord(x, y, wcs, origin=0, mode="all").icrs
    return {"x_px": x, "y_px": y, "ra_deg": float(sky.ra.deg), "dec_deg": float(sky.dec.deg),
            "epoch_utc": epoch, "epoch_status": "provisional_stack_epoch", "in_frame": True}


@pytest.fixture
def dataset(tmp_path):
    dw, rw = make_wcs([257., 257.]), make_wcs([240., 270.], 15)
    candidate = point(dw, 261., 254., "2026-01-02T00:00:00")
    candidate.update(id=1, empirical_score=20., separation_arcsec=20.)
    rx, ry = map(float, skycoord_to_pixel(pixel_to_skycoord(261., 254., dw), rw))
    paths = []
    for name, wcs, digest, src in (("d", dw, "a"*64, (261., 254.)),
                                    ("r", rw, "b"*64, (rx, ry))):
        data, rms, mask = field(src)
        maps = tmp_path / (name+".fits")
        write_products(maps, BackgroundProducts(np.zeros_like(data, dtype=np.float32),
                       data.astype(np.float32), rms.astype(np.float32), mask), wcs.to_header(), digest)
        paths.append({"path": str(maps), "sha256": sha256_file(maps)})
    d = {"schema_version": 1, "algorithm": {"name": "local_multiscale_gaussian_empirical_mad"},
         "targetname": "synthetic", "image": {"sha256": "a"*64, "width": 512, "height": 512},
         "prediction": point(dw, 256., 256., "2026-01-02T00:00:00"),
         "maps": paths[0], "candidates": [candidate], "flags": []}
    r = {"schema_version": 1, "algorithm": {"name": "photutils_background2d_two_pass"},
         "mask_bits": MASK_SCHEMA, "targetname": "synthetic",
         "image": {"sha256": "b"*64, "width": 512, "height": 512},
         "prediction": point(rw, 100., 100., "2026-01-01T00:00:00"),
         "products": {"fits": paths[1]}, "flags": []}
    dp, rp = tmp_path/"d.json", tmp_path/"r.json"
    dp.write_text(json.dumps(d))
    rp.write_text(json.dumps(r))
    return dp, rp, d, r, rx, ry


def test_wcs_vetting_cli(dataset, tmp_path):
    dp, rp, d, r, rx, ry = dataset
    output, montage = tmp_path/"v.json", tmp_path/"v.png"
    args = ["vet", "--detection", str(dp), "--reference", str(rp),
            "--output", str(output), "--montage", str(montage)]
    assert main(args) == 0
    report = json.loads(output.read_text())
    assert report["classification_counts"] == {"stationary_source_compatible": 1}
    evidence = report["candidates"][0]["reference"]
    assert evidence["x_px"] == pytest.approx(rx, abs=.001)
    assert evidence["y_px"] == pytest.approx(ry, abs=.001)
    assert evidence["matches"][0]["separation_arcsec"] < 5
    assert report["reference_minus_detection_epoch_s"] == pytest.approx(-86400)
    assert montage.exists()
    before = output.read_bytes()
    assert main(args) == 3
    assert output.read_bytes() == before


def test_same_image_guard(dataset):
    dp, rp, d, r, _, _ = dataset
    r["image"]["sha256"] = d["image"]["sha256"]
    rp.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="different original"):
        analyze_vetting(dp, rp)


def test_reference_hash_guard(dataset):
    dp, rp, _, r, _, _ = dataset
    r["products"]["fits"]["sha256"] = "0"*64
    rp.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="SHA-256"):
        analyze_vetting(dp, rp)


def test_candidate_coordinate_guard(dataset):
    dp, rp, d, _, _, _ = dataset
    d["candidates"][0]["ra_deg"] += .001
    dp.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="Candidate coordinates"):
        analyze_vetting(dp, rp)
