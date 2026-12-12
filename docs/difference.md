# Experimental two-epoch difference imaging

```sh
comettrace difference --registration results/registration.json \
  --output results/difference.json --products results/difference.fits \
  --preview results/difference.png
```

Reads an accepted registration and verifies the aligned FITS hash,
checksums, source map identity, grid, WCS and predictions. Use --aligned
to relocate it. No original modifications or network access.

Use the reference-grid positions of registration training inliers and
holdout pairs. Reject stars within 28 pixels of another registration
pair, within 80 pixels of either target prediction, with invalid
apertures/annuli, nonpositive flux, peak below 15 local pixel RMS,
moment sigma outside 0.6..3.5 pixels, axis ratio below 0.65 or centroid
offset above 2 pixels. These are engineering heuristics, not a
complete saturation/blending mask. Measure flux in radius 8 with
median sky from radii 10..13; positive residual core moments within
radius 6 estimate a circular equivalent width. Require 16 training
stars and eight holdout stars. Fit only on training inliers; selection
uses raw image measurements, not matched residual quality.

Estimate median training moment widths and convolve both images with
circular Gaussians to a nominal common width sqrt(max(width^2)+0.6^2).
This is a simple global approximation, not a measured PSF fit. Gaussian
support is ceil(4 sigma); require every input pixel in the square
footprint valid. Determine relative moving-to-reference aperture flux
scale using median log ratios, with four-MAD clipping and 0.15 log-unit
floor. Also determine a raw scale before convolution for comparison.

Held-out stars report aperture flux mismatch and local sky-subtracted
pixel L1 residual divided by reference flux, before scaling, after raw
scaling and after matching. Reject if matched median L1 exceeds raw
scaled median by more than 10% + 0.02, exceeds 0.5 in absolute terms,
or matched median flux mismatch exceeds 0.25. These thresholds are
pilot choices, not statistical guarantees. Smoothing itself reduces
noise, so lower L1 does not prove perfect PSF matching. Quality-gate
rejection writes JSON, no FITS/PNG, and exits 3. Insufficient stars
or invalid inputs exit 3 without a completed report.

Difference convention: scaled matched moving minus matched reference.
A comet visible at both epochs would ideally be negative at the old
position and positive at the new one. Forced aperture sums at both
predictions use radii 3,5,8,16. Compare with translated same-pixel-phase
apertures on a disjoint lattice within radius 384 (configurable);
exclude both prediction neighborhoods, require complete valid coverage,
at least 100 controls and positive scaled MAD. Controls may contain
stellar residuals and are not statistically independent. The signed
empirical score is not a Gaussian significance; expected_sign_score
flips the reference sign for comparison. No peak search, calibrated
false alarm probability, sensitivity limit or source identification.

Optional full-grid FITS contains REF_MATCH, MOV_MATCH, DIFFERENCE
(float32), MASK (uint8), common WCS, aligned source hash and checksums.
Existing mask bits 1,2,4 are retained; bit 8 marks unsupported input
or convolution footprints. Only mask=0 is usable. Invalid values NaN.
The prediction-region PNG uses symmetric limits +/-5 robust crop MAD
about zero, with purple invalid pixels, cyan reference prediction and
orange moving prediction. It is not a significance map. The original
aligned file remains unchanged. Output files use exclusive creation,
but a late failure may leave partial products.

No spatially varying PSF, flux-conserving reprojection, physical
photometric calibration, calibrated variance or absolute astrometry.
Real data may fail the quality gates. Future spatial kernel matching
and paired injection/recovery are needed before scientific claims.
