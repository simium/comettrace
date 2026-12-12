# Relative star registration

```sh
comettrace register --reference results/reference-background.json \
  --moving results/moving-background.json --output results/registration.json \
  --products results/aligned.fits --preview results/aligned.png
```

Reads two existing background reports and hash/checksum-verified maps.
Same target, different original files and distinct epochs are required.
No network or source file changes. Optional path overrides relocate maps.

Select compact residual peaks above 12 local pixel RMS, with valid 9x9
neighborhoods, at least 8 pixels from other above-threshold peaks, and
outside a 64-pixel exclusion radius plus centroid margin around each
epoch's prediction. Source-estimation mask bit 2 is not a science mask.
Use positive residual centroids in a 3-pixel disk and at most 64 peaks
per 256-pixel tile, prioritizing stronger peaks. These are engineering
heuristics, not catalog-confirmed stars or PSF-fitting astrometry.

Map reference centroids to moving pixels using full celestial WCS/SIP.
Match unique mutual nearest neighbors within 5 moving pixels; require
at least 24 pairs. Fit an affine correction in nominal moving coordinates:
actual moving pixel = matrix @ nominal moving pixel + offset. A fixed-seed
holdout of max(8, floor(N/4)) pairs is excluded entirely from fitting.
Iteratively reject training residual outliers using median + 4 scaled MAD
with a 0.35-pixel floor; require at least 16 training inliers. Holdout
errors are never clipped. Reject poor spatial distribution (training span
under 30% or holdout under 20% of reference width or height), correction
singular values outside 0.95..1.05 or nonpositive determinant, holdout
p90 above 1.5 moving pixels or deterioration by more than 0.15 pixels
relative to initial WCS. These thresholds are initial choices; no automatic
fallback to unrefined WCS. A quality-gate rejection writes the JSON but
no aligned maps or PNG and exits 3. Invalid input or insufficient pairs
also exit 3, without a completed report.

Optional aligned products use inverse mapping in row chunks. Bilinear
interpolation requires all four moving neighbors valid, including at
integer positions. Restrict usable aligned pixels to the convex hull of
training inlier reference stars. The reference residual and RMS are not
resampled. The moving residual and moving RMS are interpolated as pixel
values; moving RMS is only a scatter proxy, NOT propagated uncertainty.
No flux-conserving reprojection, PSF matching or photometric scaling.
The FITS HDUs REF_RESID, MOV_RESID, REF_RMS, MOV_RMS and MASK use the
reference WCS, with source map hashes and FITS checksums. Mask bits:
1 reference invalid, 2 moving interpolation unsupported, 4 outside
training hull. Only mask=0 is jointly usable. Moving values outside
the training hull are NaN. Instrument exposure coverage remains unknown.
Full-size products are about 135 MiB. Output files use exclusive creation;
partial products may remain after an output failure.

JSON records matched pairs, fit/holdout roles, residual statistics,
transform, hull, coverage and both predicted positions on the reference
sky grid. Held-out stars assess generalization of the fit but are still
selected by the initial WCS; this is relative registration, not absolute
astrometric verification. The PNG shows joint-valid pixels in both
panels with residual/local-RMS display stretch (-3 to +8), cyan reference
prediction and orange moving prediction on the common grid. It is not
a photometric comparison. No difference imaging or comet detection.
