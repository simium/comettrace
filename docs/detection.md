# Guided detection (experimental)

```sh
comettrace detect --background results/background.json \
  --search-radius 64 --control-radius 384 --scales 1 2 4 8 \
  --threshold 5 --output results/detection.json --overlay results/detection.png
```

Requires the science extra and the multi-extension FITS product from
background modelling. --maps can relocate the product. SHA-256, source
identity, HDU checksums, dimensions and prediction WCS consistency are
checked. No network or original image modification. The algorithm uses
only a local cutout, not the entire frame for filtering.

Gaussian kernels use standard deviations 1, 2, 4 and 8 pixels, with
square support truncated at ceil(4 sigma). The residual filter response
is calibrated using median and scaled MAD of disjoint control footprints
in a local annulus outside the search region. The fixed lattice spacing
is 2*support+1. Control footprints must avoid invalid pixels and source
and target estimation masks. Search footprints exclude invalid/RMS
pixels only; source and target masks do not erase astronomical sources.
At least 100 control samples and positive MAD are required for each scale.
Insufficient scales are explicitly reported rather than silently accepted.
Large scales may need a larger control radius, especially in crowded fields.

The empirical score is (response - control median)/control MAD sigma.
This accounts empirically for pixel correlations on a given filter scale,
but control selection, spatial nonstationarity, multiple trials and
remaining sources can bias scores. A score of five is NOT a calibrated
five-sigma detection probability. The threshold is an initial engineering
choice. No sensitivity or false alarm probability has been established.
A search with no proposals is not a calibrated non-detection.

Peaks above threshold are ranked by empirical score, with proximity-based
cross-scale deduplication (which may merge nearby sources). Positive
residual weighted centroids are approximate, not PSF fits or precision
astrometry. Sky positions use the unverified stack WCS. Candidates may
be stars, artifacts or blends; there is no catalogue rejection or motion
verification. Candidate count is reported before the configurable limit.
The optional native pixel search-area PNG shows cyan prediction and search
circle, numbered orange source candidates. It is not a measurement product.

Forced aperture sums at the predicted position (radii 3, 5, 8, 16 px)
include valid residual pixels even when source/target mask bits are set.
Invalid or truncated apertures have null sums. Control apertures use the
same subpixel phase and a disjoint lattice; empirical scatter and score
are reported when enough controls exist. No magnitude calibration,
background covariance model, or aperture correction is attempted.
Seeded synthetic tests cover compact/diffuse sources, absent sources,
invalid pixels, edge coverage, insufficient controls and provenance.
Injection/recovery on original images is a subsequent milestone.
