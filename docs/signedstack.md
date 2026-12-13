# Signed difference stacking (experimental)

```sh
comettrace signedstack --difference results/K1-difference.json \
  --radius 128 --control-radius 384 --output results/K1-signedstack.json \
  --products results/K1-signedstack.fits --preview results/K1-signedstack.png
```

Reads the accepted difference report and its existing matched FITS. The
input convention must be scaled matched moving minus matched reference.
Uses the same hash, FITS checksum, source identity, scale, shape, WCS
and prediction checks as cometstack. No network or original modifications.

Sample -D at the reference prediction and +D at the moving prediction,
each on the same integer-offset grid around its fractional position.
Combine with fixed weights 0.5 and 0.5. Both signs should be positive
for emission present at the respective epoch; one night alone contributes
half its signed signal. Strict bilinear interpolation requires all four
native neighbors valid. Only jointly supported pixels are combined.

Require predicted separation greater than 132 pixels (twice the 64-pixel
exclusion radius plus two-pixel interpolation margin). Exclude offsets
within 66 pixels of either opposite-sign predicted position, even in
the control region. This guard does not model very extended coma tails.
Target and controls use the same signed combination. Forced circular
apertures of radius 3, 5, 8, 16 pixels are compared with paired translated
control apertures on a lattice; exclude the central 64 pixels plus
aperture/interpolation margin, and require complete valid coverage.
Report paired control counts, median/MAD scores, descriptive Pearson
correlation of signed aperture sums, and individual-to-combined
scatter ratios. At least 100 controls and positive MAD are required.
Control pairs can share original pixels with other pairs, and both
cutouts come from one difference image; no independence or theoretical
sqrt(2) gain is assumed. The controls may contain subtraction artifacts.
No target-tuned weighting, peak search or calibrated significance.

FITS extensions REF_SIGNED, MOV_SIGNED, STACK are float32 and NaN outside
joint usable coverage. COUNT is native cutout support (0,1,2) before the
opposite-prediction guard. MASK bits 1 and 2 indicate native unsupported
reference or moving cutouts; bit 4 indicates opposite prediction
exclusion. Linear pixel-offset coordinates have no single celestial WCS.
The PNG uses one symmetric intensity stretch in three panels; dark
negative, gray zero, bright positive, purple unavailable. It is not a
significance map. Output files use exclusive creation and checksums;
late failures may leave earlier products.

An apparent positive stack is not identification: imperfect subtraction
and changing brightness can mimic or obscure emission. No calibrated
detection limit or false alarm probability is established. Validation
includes synthetic moving sources, opposite sign, stationary cancellation,
coverage guards, paired correlation and provenance.
