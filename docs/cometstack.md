# Two-night comet-centered stacking (experimental)

```sh
comettrace cometstack --difference results/difference.json \
  --radius 128 --control-radius 384 --weights equal \
  --output results/cometstack.json --products results/cometstack.fits \
  --preview results/cometstack.png
```

Reads the accepted difference report and matched FITS products, not the
signed DIFFERENCE extension for stacking. Verify SHA-256, FITS checksums,
source identity, scale, shapes, WCS and predicted positions. REF_MATCH
and MOV_MATCH already share a nominal PSF and relative flux scale.
Use --matched to relocate the product. Original files are read-only.

For each night, sample at its fractional predicted x,y on the reference
grid plus common integer pixel offsets. Strict bilinear interpolation
requires all four native neighbors valid even at integer coordinates.
A local translation on this grid is an approximation to comet-centric
sky alignment. No new celestial WCS is assigned to the combined frame.
The central output pixel is the prediction, not a measured centroid.
Only joint-support pixels enter the stack; no single-epoch fallback.
The output radius is 128 pixels by default (257 x 257). Control
measurements use a larger cutout of radius 384, adjustable up to 1024.

Equal weights are the default. Optional empirical weights are proportional
to inverse squared robust scatter of matched 5-pixel aperture sums in
each epoch, normalized to sum to one. The paired controls use the same
relative offsets in both cutouts, on a disjoint lattice with a central
64-pixel exclusion plus aperture/interpolation margin. Require 100
controls and positive MAD to use empirical weighting. These are
descriptive aperture-scale noise proxies, not propagated variance.
Do not optimize weights by looking at the target. Weight estimation
and score calibration share a control sample; no independent
completeness or false-alarm calibration.

For radii 3,5,8,16 report forced sums in each nightly cutout and the
combined image, robust paired control median/MAD, empirical score,
and individual-to-combined aperture-scatter ratios. Controls can
contain stars; they are not known blank sky. Ratios are not calibrated
SNR gains and can be below one. Unavailable measurements remain null.
The mean retains flux scaling and can be affected by real brightness
evolution. Two epochs cannot robustly reject stationary stars or
outliers. No clipping, median rejection or source suppression.

FITS extensions REF_COMET, MOV_COMET, STACK contain float32 values on
the same joint support; COUNT reports how many nights have valid
interpolation (0,1,2), MASK bits 1 and 2 mark unsupported nights.
All float maps are NaN where either epoch is unsupported. Linear
offset coordinates are in reference-grid pixel units, not RA/DEC.
The PNG contains three panels with identical instrumental intensity
stretch and a fixed central prediction marker. Purple marks invalid
pixels. Output files use exclusive creation with FITS checksums and
JSON provenance. A late write failure can leave earlier products.

This is a two-night stack of already stacked images, not shift-and-add
of raw exposures. No absolute calibration, source identification,
calibrated detection significance or flux-conserving reprojection.
Future work includes combining signed differences, registration of
individual exposures and injection/recovery through the full pipeline.
