"""Read-only FITS inspection with explicit HDU and physical pixel statistics."""
import hashlib
from pathlib import Path

import numpy as np
from astropy.io import fits

from comettrace.astrometry.wcs import inspect_wcs
from comettrace.models import ImageLayout, ImageStatistics, Observation
from comettrace.timing import inspect_timing

FITS_SUFFIXES = (".fit", ".fits", ".fts", ".fit.gz", ".fits.gz", ".fts.gz")


def discover_fits(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise ValueError(f"Input does not exist: {path}")
    return sorted(p for p in path.rglob("*")
                  if p.is_file() and p.name.lower().endswith(FITS_SUFFIXES))


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def image_statistics(plane: np.ndarray) -> ImageStatistics:
    finite = np.isfinite(plane)
    count = int(np.count_nonzero(finite))
    invalid = plane.size - count
    max_count = (int(np.count_nonzero(plane == np.iinfo(plane.dtype).max))
                 if plane.dtype.kind == "u" else None)
    if not count:
        return ImageStatistics(count, invalid, None, None, None, None, None, max_count)
    values = plane[finite].astype(np.float64, copy=False)
    median = float(np.median(values))
    sigma = float(1.4826 * np.median(np.abs(values - median)))
    return ImageStatistics(count, invalid, float(values.min()), float(values.max()),
                           median, sigma, float(np.percentile(values, 95)), max_count)


def inspect_fits(path: Path, *, hdu_index: int = 0, assume_utc: bool = False) -> Observation:
    if hdu_index < 0:
        raise ValueError("HDU index must be non-negative")
    digest = sha256_file(path)
    with fits.open(path, mode="readonly", memmap=False, uint=True) as hdul:
        hdul.verify("exception")
        if hdu_index >= len(hdul):
            raise ValueError(f"HDU {hdu_index} does not exist")
        hdu = hdul[hdu_index]
        if not isinstance(hdu, (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU)):
            raise ValueError("Selected HDU is not an image")
        # Scaling the image can change Astropy's in-memory header.
        header = hdu.header.copy()
        data = hdu.data
        if data is None or data.size == 0:
            raise ValueError("Selected HDU has no image pixels")
        flags: list[str] = []
        pattern = str(header.get("BAYERPAT", "")).strip().upper() or None
        if data.ndim == 2:
            if pattern is not None and pattern not in {"RGGB", "GRBG", "GBRG", "BGGR"}:
                raise ValueError("Unsupported Bayer pattern")
            layout = ImageLayout.BAYER if pattern else ImageLayout.MONO
            planes = (data,)
        elif data.ndim == 3 and data.shape[0] == 3 and not str(header.get("CTYPE3", "")).strip():
            layout = ImageLayout.COLOR_PLANAR
            planes = tuple(data[i] for i in range(3))
            flags.append("three_planes_assumed_color_order_unknown")
            if pattern:
                flags.append("bayer_keyword_retained_on_color_cube")
        else:
            raise ValueError(f"Unsupported image shape or axis semantics: {data.shape}")
        if data.dtype.kind not in "iuf":
            raise ValueError(f"Unsupported pixel dtype: {data.dtype}")
        height, width = data.shape[-2:]
        return Observation(str(path), digest, hdu_index, tuple(data.shape), str(data.dtype),
                           int(header["BITPIX"]), float(header.get("BZERO", 0)),
                           float(header.get("BSCALE", 1)), layout, pattern,
                           str(header["BUNIT"]) if "BUNIT" in header else None,
                           tuple(image_statistics(plane) for plane in planes),
                           inspect_timing(header, assume_utc=assume_utc),
                           inspect_wcs(header, width, height), tuple(flags))
