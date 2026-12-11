import json

import numpy as np
import pytest
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS, Sip

from comettrace.cli import main
from comettrace.fitsio import inspect_fits, sha256_file
from comettrace.models import ImageLayout, ObservationType, WCSStatus
from comettrace.timing import inspect_timing


def test_bayer_scaled_read_only(tmp_path):
    path = tmp_path / "light.fit"
    header = fits.Header({"BAYERPAT": "GRBG", "EXPTIME": 20.0, "TOTALEXP": 20.0,
                          "DATE-OBS": "2026-01-01T00:00:00.123456"})
    fits.writeto(path, np.array([[0, 65535], [100, 200]], dtype=np.uint16), header)
    before = sha256_file(path)
    result = inspect_fits(path)
    assert result.sha256 == before == sha256_file(path)
    assert result.layout == ImageLayout.BAYER
    assert result.dtype == "uint16"
    assert result.bzero == 32768
    assert result.planes[0].unsigned_max_count == 1
    assert result.planes[0].median == 150
    assert result.timing.effective_epoch_utc is None
    assert result.wcs.status == WCSStatus.MISSING
    assumed = inspect_fits(path, assume_utc=True).timing
    assert assumed.effective_epoch_utc == "2026-01-01T00:00:10.123456"
    assert "assumed_utc" in assumed.flags


def test_stack_sip(tmp_path):
    path = tmp_path / "stack.fit"
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [16., 16.]
    wcs.wcs.crval = [359.99, 70.]
    wcs.wcs.cdelt = [-.001, .001]
    wcs.wcs.ctype = ["RA---TAN-SIP", "DEC--TAN-SIP"]
    a = np.zeros((3, 3))
    b = np.zeros((3, 3))
    a[2, 0] = 1e-6
    b[0, 2] = 1e-6
    wcs.sip = Sip(a, b, None, None, wcs.wcs.crpix)
    header = wcs.to_header(relax=True)
    header.update({"BAYERPAT": "GRBG", "EXPTIME": 20., "TOTALEXP": 920.,
                   "STACKCNT": 46, "TIMESYS": "UTC", "DATE-OBS": "2026-01-01T00:20:00",
                   "DATE-AVG": "2026-01-01T00:20:10"})
    fits.writeto(path, np.zeros((3, 32, 32), dtype=np.uint16), header)
    result = inspect_fits(path)
    assert result.layout == ImageLayout.COLOR_PLANAR
    assert len(result.planes) == 3
    assert result.timing.observation_type == ObservationType.STACKED
    assert result.timing.effective_epoch_utc is None
    assert result.wcs.status == WCSStatus.UNVERIFIED
    assert result.wcs.has_sip
    assert result.wcs.max_roundtrip_error_px < .001


def test_float_invalid_and_hdu(tmp_path):
    path = tmp_path / "image.fits"
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(np.array([[np.nan, 2.], [np.inf, 4.]]))]).writeto(path)
    with pytest.raises(ValueError):
        inspect_fits(path)
    result = inspect_fits(path, hdu_index=1)
    assert result.planes[0].invalid_count == 2
    assert result.planes[0].median == 3.
    with pytest.raises(ValueError):
        inspect_fits(path, hdu_index=-1)


def test_timing_explicit_scale():
    header = fits.Header({"STACKCNT": 1, "EXPTIME": 10., "TIMESYS": "TAI",
                          "DATE-OBS": "2026-01-01T00:00:00"})
    timing = inspect_timing(header)
    assert abs((Time(timing.effective_epoch_utc, scale="utc") -
                Time("2026-01-01T00:00:05", scale="tai")).sec) < 1e-3


def test_cli_partial_and_no_overwrite(tmp_path, capsys):
    fits.writeto(tmp_path / "good.fit", np.zeros((2, 2), dtype=np.uint16))
    (tmp_path / "bad.fit").write_text("not FITS")
    assert main(["inspect", str(tmp_path), "--format", "json"]) == 6
    report = json.loads(capsys.readouterr().out)
    assert len(report["observations"]) == len(report["errors"]) == 1
    assert main(["inspect", str(tmp_path), "--output", str(tmp_path / "good.fit")]) == 3


def test_unsupported_cube(tmp_path):
    path = tmp_path / "cube.fit"
    fits.writeto(path, np.zeros((4, 3, 3)))
    with pytest.raises(ValueError, match="Unsupported"):
        inspect_fits(path)
