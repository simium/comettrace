# Projection of a stack ephemeris

```sh
comettrace project --ephemeris results/ephemeris.json \
  --output results/projection.json --overlay results/comet-prediction.png \
  --roi results/comet-roi.png
```

The stack FITS path is read from the ephemeris; use --image to relocate the
file if necessary. Its SHA-256 must match. HDU 0 is the default because
the current ephemeris schema does not retain the stack HDU index; select
--hdu explicitly for non-primary image extensions. Files are read-only.
No external service is contacted. Output files are created exclusively;
if an error occurs while writing multiple products, some may remain.

The input must have exactly one stack prediction and astrometric ICRF
coordinates. Astropy transforms the ICRS SkyCoord through the celestial WCS
with all distortions including SIP (origin=0). Pixel coordinates are x,y
with pixel centers 0 through width-1 and height-1; the image footprint
includes the half-pixel edges. Arrays are indexed y,x. PNG row zero is
FITS array row zero, with no rotation, flip, or resampling. A successful
round trip checks numerical consistency, not absolute astrometric accuracy.

Each frame's celestial prediction is projected on the **stack WCS**, not on
that frame's own image. This gives a predicted sky track on the star-aligned
stack under the assumed membership/epoch conventions. It does not measure
motion. The cyan marker is the predicted effective-epoch location; orange
segments show the trajectory. The marker radius is a visual aid, not a
confidence interval. Formal orbital uncertainties are reported separately
from unmeasured WCS/clock errors.

Preview images use native-resolution display pixels: mono or raw Bayer
mosaic as-is, planar color via an equal-weight mean (no channel-order
assumption). Stretch defaults to percentiles 1 and 99.8 followed by asinh
strength 10. Set --low-percentile, --high-percentile, --asinh-strength (0
for linear). All previews are 8-bit, annotated, and unsuitable for
photometry. The ROI defaults to a 129 x 129 pixel crop around the nearest
pixel center (radius 64); clipping and crop origin are recorded. If the
prediction is out of frame, no ROI is written. JSON-only projection does
not apply a display stretch. A missing or invalid WCS is an error; this
version does not plate-solve or register frames.

Reference: https://docs.astropy.org/en/stable/api/astropy.wcs.utils.skycoord_to_pixel.html
