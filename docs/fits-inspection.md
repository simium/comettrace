# FITS inspection (Sprint 1)

Use `comettrace inspect observations/ --format json --output results/inspection.json`.
Directory input is recursive. The default HDU is 0; use --hdu for an image extension.
Reports never overwrite existing files. Input files are opened read-only, one at a time,
with scaled physical values and memory mapping disabled. A SHA-256 digest records provenance.

Two-dimensional monochrome and standard Bayer mosaics are supported. Three-plane
images without a third-axis type are provisionally treated as planar colour;
plane ordering is unknown. No demosaicing or grayscale conversion is performed.
Other cubes are rejected. Statistics are per stored plane, after FITS scaling;
MAD sigma is a global dispersion, not calibrated sky noise. Unsigned maximum
counts describe digital clipping candidates, not a measured detector saturation threshold.

Raw timestamps are kept separate from derived UTC epochs. Missing TIMESYS is
flagged; --assume-utc opts into a provisional UTC interpretation. For a known
single exposure, DATE-AVG or DATE-OBS + EXPTIME/2 is used, with its source recorded.
Stack epochs are deliberately left unknown even if DATE-AVG exists: membership,
weights and time semantics are not yet established. Sequence analysis follows later.

WCS inspection uses full celestial transformations including SIP and tests the
centre and four corners. Pixel scales are at the reference projection plane.
Passing this check does not verify absolute astrometry.

JSON uses schema_version 1. Errors are per file and do not stop the remaining
batch. Exit 0: all inspected; 3: invalid input/no successful files/output error;
6: partial batch. Missing WCS or an unknown epoch is not a read error.
Reports contain filenames and potentially sensitive observation times; keep
them local. No network retrieval, plate solving or detection is implemented.

References: https://docs.astropy.org/en/stable/io/fits/usage/image.html
and https://docs.astropy.org/en/stable/api/astropy.wcs.WCS.html
