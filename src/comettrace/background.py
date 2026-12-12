"""Background and empirical noise modelling on original FITS pixels."""
from dataclasses import dataclass
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.stats import SigmaClip
from astropy.wcs import WCS
from photutils.background import Background2D, MedianBackground, MADStdBackgroundRMS
from scipy.ndimage import binary_dilation
from PIL import Image

from comettrace.astrometry.projection import project_point
from comettrace.fitsio import sha256_file

INVALID = 1
SOURCE = 2
TARGET = 4
BAD_RMS = 8


@dataclass(slots=True)
class BackgroundProducts:
    background: np.ndarray
    residual: np.ndarray
    rms: np.ndarray
    mask: np.ndarray


def _integer(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")


def analysis_plane(data, header):
    """Equal-weight mean of physical values, not a calibrated luminance."""
    if data.dtype.kind not in "iuf":
        raise ValueError("Unsupported FITS pixel dtype")
    invalid = ~np.isfinite(data)
    if data.dtype.kind == "u":
        invalid |= data == np.iinfo(data.dtype).max
    if data.ndim == 2 and not str(header.get("BAYERPAT", "")).strip():
        plane = data.astype(np.float32)
        layout = "mono"
    elif data.ndim == 3 and data.shape[0] == 3 and not str(header.get("CTYPE3", "")).strip():
        plane = np.mean(data, axis=0, dtype=np.float32)
        invalid = np.any(invalid, axis=0)
        layout = "equal_weight_planar_mean"
    else:
        raise ValueError("Background modelling requires mono or planar three-channel data; raw Bayer unsupported")
    invalid |= ~np.isfinite(plane)
    plane[invalid] = np.nan
    return plane, invalid, layout


def _estimate(plane, mask, box_size, filter_size):
    return Background2D(
        plane, (box_size, box_size), mask=mask, exclude_percentile=50,
        filter_size=(filter_size, filter_size),
        sigma_clip=SigmaClip(sigma=3.0, maxiters=5, cenfunc="median", stdfunc="mad_std"),
        bkg_estimator=MedianBackground(sigma_clip=None),
        bkg_rms_estimator=MADStdBackgroundRMS(sigma_clip=None))


def model_background(plane, invalid, *, x, y, box_size=128, filter_size=3,
                     source_sigma=5.0, dilation=3, protect_radius=16):
    """Two-pass background fit, then robust RMS of background-subtracted data."""
    _integer(box_size, "box size", 16, 1024)
    _integer(filter_size, "filter size", 1, 7)
    _integer(dilation, "dilation", 0, 20)
    _integer(protect_radius, "target protection radius", 1, 256)
    _positive(source_sigma, "source sigma")
    if filter_size % 2 == 0:
        raise ValueError("Filter size must be odd")
    if plane.ndim != 2 or invalid.shape != plane.shape:
        raise ValueError("Invalid image/mask shape")
    height, width = plane.shape
    if min(height, width) < 2 * box_size:
        raise ValueError("Image must have at least two background boxes per axis")
    if not math.isfinite(x) or not math.isfinite(y) or not (-.5 <= x < width-.5 and -.5 <= y < height-.5):
        raise ValueError("Predicted position outside image")
    invalid = np.asarray(invalid, dtype=bool) | ~np.isfinite(plane)
    yy, xx = np.ogrid[:height, :width]
    target = (xx-x)**2 + (yy-y)**2 <= protect_radius**2
    initial_mask = invalid | target
    initial = _estimate(plane, initial_mask, box_size, filter_size)
    initial_bg = np.asarray(initial.background, dtype=np.float32)
    initial_rms = np.asarray(initial.background_rms, dtype=np.float32)
    peaks = (~initial_mask & np.isfinite(initial_rms) & (initial_rms > 0) &
             ((plane - initial_bg) > source_sigma * initial_rms))
    if dilation:
        peaks = binary_dilation(peaks, iterations=dilation)
    del initial, initial_bg, initial_rms
    fit_mask = initial_mask | peaks
    final = _estimate(plane, fit_mask, box_size, filter_size)
    background = np.asarray(final.background, dtype=np.float32)
    del final
    residual = np.asarray(plane - background, dtype=np.float32)
    # Estimate scatter after removal of the large-scale gradient, not from raw tiles.
    noise_model = _estimate(residual, fit_mask, box_size, filter_size)
    rms = np.asarray(noise_model.background_rms, dtype=np.float32)
    del noise_model
    invalid |= ~np.isfinite(background) | ~np.isfinite(residual)
    bad_rms = ~np.isfinite(rms) | (rms <= 0)
    mask = (invalid.astype(np.uint8) * INVALID | peaks.astype(np.uint8) * SOURCE |
            target.astype(np.uint8) * TARGET | bad_rms.astype(np.uint8) * BAD_RMS)
    residual[invalid] = np.nan
    rms[invalid | bad_rms] = np.nan
    if not np.any(mask == 0):
        raise ValueError("No valid unmasked background pixels")
    return BackgroundProducts(background, residual, rms, mask)


def _stats(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if not values.size:
        return {"count": 0, "median": None, "mad_sigma": None}
    med = float(np.median(values))
    return {"count": int(values.size), "median": med,
            "mad_sigma": float(1.4826 * np.median(np.abs(values-med)))}


def _summaries(plane, products, region):
    valid = region & ((products.mask & (INVALID | BAD_RMS)) == 0)
    sky = valid & ((products.mask & (SOURCE | TARGET)) == 0)
    return {"raw_valid": _stats(plane[valid]),
            "residual_valid": _stats(products.residual[valid]),
            "residual_unmasked_sky": _stats(products.residual[sky]),
            "model_rms_valid": _stats(products.rms[valid]),
            "model_background_valid": _stats(products.background[valid])}


def analyze_background(projection: Path, *, image_path=None, box_size=128, filter_size=3,
                       source_sigma=5.0, dilation=3, protect_radius=16):
    raw = projection.read_bytes()
    source = json.loads(raw)
    if (source["schema_version"] != 1 or
        source["coordinate_type"] != "topocentric_astrometric_ICRF" or
        source["pixel_convention"] != "zero_based_x_y_array_y_x_png_top_left"):
        raise ValueError("Unsupported projection schema or coordinate convention")
    if source["wcs"]["status"] != "unverified":
        raise ValueError("Expected internally validated, unverified celestial WCS")
    point = source["prediction"]
    if not point["in_frame"]:
        raise ValueError("Predicted position outside image")
    info = source["image"]
    path = Path(info["path"]) if image_path is None else Path(image_path)
    digest = sha256_file(path)
    if digest != info["sha256"]:
        raise ValueError("FITS SHA-256 does not match projection")
    hdu_index = info["hdu_index"]
    if type(hdu_index) is not int or hdu_index < 0:
        raise ValueError("Invalid HDU index")
    with fits.open(path, mode="readonly", memmap=False, uint=True) as hdul:
        hdul.verify("exception")
        if hdu_index >= len(hdul):
            raise ValueError("Selected HDU does not exist")
        hdu = hdul[hdu_index]
        if not isinstance(hdu, (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU)):
            raise ValueError("Selected HDU is not an image")
        header = hdu.header.copy()
        data = hdu.data
        if data is None or list(data.shape) != info["shape"]:
            raise ValueError("Image shape does not match projection")
        plane, invalid, layout = analysis_plane(data, header)
    height, width = plane.shape
    if (width, height) != (info["width"], info["height"]):
        raise ValueError("Image dimensions do not match projection")
    wcs = WCS(header, naxis=2)
    if not wcs.has_celestial:
        raise ValueError("Missing celestial WCS")
    recomputed = project_point(wcs, point, width, height)
    x, y = recomputed["x_px"], recomputed["y_px"]
    if math.hypot(x-point["x_px"], y-point["y_px"]) > 0.001 or not recomputed["in_frame"]:
        raise ValueError("Predicted pixel coordinates do not match FITS WCS")
    products = model_background(plane, invalid, x=x, y=y, box_size=box_size,
                                filter_size=filter_size, source_sigma=source_sigma,
                                dilation=dilation, protect_radius=protect_radius)
    yy, xx = np.ogrid[:height, :width]
    local = (xx-x)**2 + (yy-y)**2 <= 32**2
    report = {
        "schema_version": 1, "source_projection_sha256": hashlib.sha256(raw).hexdigest(),
        "image": {**info, "path": str(path), "sha256": digest, "analysis_layout": layout,
                  "bunit": header.get("BUNIT")},
        "targetname": source["targetname"], "prediction": recomputed,
        "algorithm": {"name": "photutils_background2d_two_pass",
                      "box_size_px": box_size, "filter_size_boxes": filter_size,
                      "sigma_clip": 3.0, "sigma_clip_maxiters": 5,
                      "exclude_percentile": 50, "source_threshold_sigma": source_sigma,
                      "source_dilation_iterations": dilation,
                      "target_protection_radius_px": protect_radius,
                      "noise_estimator": "MADStdBackgroundRMS_on_residual",
                      "photutils_version": version("photutils"),
                      "astropy_version": version("astropy"), "numpy_version": version("numpy"),
                      "scipy_version": version("scipy")},
        "mask_bits": {"invalid_or_unsigned_max": INVALID, "source_estimation_exclusion": SOURCE,
                      "target_estimation_exclusion": TARGET, "invalid_rms": BAD_RMS},
        "mask_counts": {name: int(np.count_nonzero(products.mask & bit))
                        for name, bit in (("invalid", INVALID), ("source", SOURCE),
                                          ("target", TARGET), ("invalid_rms", BAD_RMS))},
        "global": _summaries(plane, products, np.ones(plane.shape, dtype=bool)),
        "local_radius_px": 32, "local": _summaries(plane, products, local),
        "flags": list(source["flags"]) + [
            "background_model_not_detection", "rms_empirical_not_photon_uncertainty",
            "correlated_stack_noise_not_modelled", "coverage_mask_unavailable",
            "unsigned_max_mask_not_calibrated_saturation",
            "extended_emission_may_be_absorbed_by_background_model"],
    }
    out_header = wcs.to_header(relax=True)
    if header.get("BUNIT"):
        out_header["BUNIT"] = header["BUNIT"]
    return report, products, out_header


def write_products(path: Path, products: BackgroundProducts, header, source_hash: str):
    """One multi-extension FITS product; spatial WCS preserved for each map."""
    primary = fits.PrimaryHDU()
    primary.header["ORIGSHA"] = source_hash
    extensions = []
    for name, data in (("BACKGROUND", products.background), ("RESIDUAL", products.residual),
                       ("RMS", products.rms), ("MASK", products.mask)):
        h = header.copy()
        if name == "MASK":
            h.pop("BUNIT", None)
            h["MBIT1"] = "Invalid or unsigned max"
            h["MBIT2"] = "Source background exclusion"
            h["MBIT4"] = "Target background exclusion"
            h["MBIT8"] = "Invalid RMS"
        extensions.append(fits.ImageHDU(data=data, header=h, name=name))
    path.parent.mkdir(parents=True, exist_ok=True)
    # Astropy does not recognize Python's "xb" file-object mode.
    # Preserve exclusive creation at the OS level while exposing "wb" to Astropy.
    def exclusive_opener(filename, flags):
        return os.open(filename, flags | os.O_EXCL, 0o600)

    with open(path, "wb", opener=exclusive_opener) as stream:
        fits.HDUList([primary, *extensions]).writeto(stream, checksum=True)


def write_preview(path: Path, products: BackgroundProducts):
    """Unannotated native-resolution preview of residual / local RMS."""
    with np.errstate(divide="ignore", invalid="ignore"):
        standardized = products.residual / products.rms
    good = np.isfinite(standardized)
    pixels = np.zeros(standardized.shape, dtype=np.uint8)
    pixels[good] = np.rint(np.clip((standardized[good] + 3) / 11, 0, 1)*255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        Image.fromarray(pixels).save(stream, format="PNG")
