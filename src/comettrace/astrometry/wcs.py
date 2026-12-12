"""Numerical inspection of an existing two-dimensional celestial WCS."""
import warnings

import numpy as np
from astropy.io.fits import Header
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales, wcs_to_celestial_frame

from comettrace.models import WCSInspection, WCSStatus


def inspect_wcs(header: Header, width: int, height: int) -> WCSInspection:
    ctype = [str(header.get(f"CTYPE{i}", "")).upper() for i in (1, 2)]
    if not any(t.startswith(("RA", "DEC", "GLON", "GLAT", "ELON", "ELAT")) for t in ctype):
        return WCSInspection(WCSStatus.MISSING)
    flags = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            wcs = WCS(header, naxis=2)
            if not wcs.has_celestial:
                return WCSInspection(WCSStatus.INVALID, flags=("not_celestial",))
            frame = wcs_to_celestial_frame(wcs).name
            scales = np.abs(proj_plane_pixel_scales(wcs)) * 3600
            x = np.array([0, width - 1, 0, width - 1, (width - 1) / 2])
            y = np.array([0, 0, height - 1, height - 1, (height - 1) / 2])
            sky = wcs.pixel_to_world(x, y)
            xx, yy = wcs.world_to_pixel(sky)
            error = float(np.max(np.hypot(xx - x, yy - y)))
        if caught:
            flags.append("wcs_library_warning")
        if not np.all(np.isfinite(scales)) or np.any(scales <= 0) or not np.isfinite(error):
            return WCSInspection(WCSStatus.INVALID, flags=("nonfinite_transform",))
        if error > 0.01:
            return WCSInspection(WCSStatus.INVALID, max_roundtrip_error_px=error,
                                 flags=("roundtrip_exceeds_0.01_px",))
        return WCSInspection(WCSStatus.UNVERIFIED, frame, wcs.sip is not None,
                             (float(scales[0]), float(scales[1])), error, tuple(flags))
    except Exception as exc:
        # A bad WCS must not discard otherwise readable image data.
        return WCSInspection(WCSStatus.INVALID, flags=("wcs_error:" + type(exc).__name__,))
