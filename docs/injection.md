# Paired synthetic injection and recovery (pilot)

```sh
comettrace inject --background results/background.json \
  --profiles compact diffuse elongated --peak-rms 0.5 2 8 \
  --trials 2 --seed 42 --output results/injection.json
```

Reads the original hash-matched stack specified by the background report
(not its processed maps). The background configuration is reused and its
prediction is checked against the original WCS. No original files are
modified; injected images exist in memory only. Output JSON is exclusive.
No network or additional dependencies.

Gaussian profiles use standard deviations (major, minor) of (1.5,1.5),
(8,8), and (12,4) pixels, the last rotated 30 degrees from +x toward +y.
The continuous Gaussian is sampled at pixel centers and truncated at
elliptical radius four sigma. No shot noise, clipping, quantization,
instrument PSF model or physical coma profile is simulated. Injection
occurs on the original scaled equal-channel analysis plane before fitting,
equivalent to adding equal signal to each valid channel before averaging
in linear arithmetic. Invalid original pixels remain excluded.
These are experiments on existing stacked data, not raw-light sensitivity.

The first trial is the actual predicted position; subsequent positions
are sampled uniformly in a 48-pixel disk with a fixed seed. Each position
is treated as a mock prediction, including its own protected background
region. For every position, rerun the production background model on
the unchanged plane as the paired baseline. Then add one synthetic source
at a time and rerun full-image background estimation, source masking and
local noise estimation with identical settings. Peak brightness is a
multiple of the local baseline pixel RMS, not a significance or magnitude.

Compact profiles use the production compact detector (scales 1,2;
control radius 384). Diffuse/elongated profiles use the diffuse detector
(scales 4,8,12; control radius 960 and 0.6 minimum coverage).
Both use search radius 64 and threshold 5. The matching tolerances
are 3 pixels compact and 8 pixels diffuse. A matched peak must use a
scale available at the trial center in both baseline and injected runs.
If baseline already has a qualifying match, label baseline_confused.
No common calibrated scale or truncated peak lists are indeterminate.
Otherwise classify recovered or not_recovered from the injected peaks.
No injection-free baseline is assumed to be genuinely empty sky.

Report full trial truth, paired baseline evidence, injected evidence,
counts by outcome and conditional recovery fraction among evaluable
trials (exclude confused and indeterminate, report those counts separately).
The paired residual retention is summed residual difference divided by
actual injected signal on common valid pixels within the injected support;
it can exceed 1 or be negative when the fitted background changes.
Diffuse mask transmission is the fraction of injected signal surviving
invalid/RMS/source-mask exclusions, not the recovered flux. Record actual
injected sum and the fraction of the nominal profile sum represented.
Uncalibrated measurements remain null.

This pilot is intentionally small. Nearby trial positions overlap and
are not independent. Recovery fractions from two positions are descriptive,
not a completeness curve or confidence interval. A larger prespecified
sampling campaign, varied profiles and calibrated photometric zero points
are needed for limiting magnitudes or defensible statistical upper limits.
No stationary-source vetting or multi-epoch recovery is tested here.
