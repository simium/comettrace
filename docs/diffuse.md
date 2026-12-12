# Experimental diffuse-source search

```sh
comettrace diffuse --background results/background.json \
  --scales 4 8 12 --search-radius 64 --control-radius 640 \
  --min-coverage 0.6 --output results/diffuse.json --preview results/diffuse.png
```

This separate command leaves compact-source detection and vetting unchanged.
It uses existing hash- and checksum-verified background products, without
network access or modifying input files. Only a local cutout is filtered.

For each Gaussian sigma, truncate the square kernel at ceil(4 sigma).
Exclude nonfinite/invalid pixels, nonpositive RMS and the source-estimation
mask (bit 2), both in search and control regions. The protected-target bit
does not exclude target signal; it excludes control footprints. Weighted
kernel coverage is the surviving fraction of Gaussian weight, not the
instrument exposure coverage. Require at least 0.6 by default and a full
geometric footprint within the cutout. Compute masked weighted means of
residual and pixel RMS. Divide the former by the latter as a local noise
normalization, **not** as a filter uncertainty.

Empirically calibrate this normalized response with median and scaled MAD
of disjoint control footprints in a surrounding annulus. Use a fixed
lattice with spacing 2*support+1, and exclude controls within the search
region plus the square support diagonal. Controls must also fit within
the outer radius. Group by fixed 0.1-wide weighted coverage bins; at least
100 controls and nonzero MAD are required in each used bin. Uncalibrated
scores remain null. Coverage strata do not match exact mask geometry,
noise covariance or background structure; calibration is experimental.

Report the response and empirical score at the nearest predicted pixel,
its offset from the fractional prediction, per-bin control statistics,
and counts of covered and calibrated search pixels. Propose local maxima
of the continuous normalized response only when the corresponding empirical
score reaches threshold 5. Per-scale peaks are not deduplicated and are
not identified objects. The optional PNG shows each scale's score map
(-3 to +8 display stretch), purple unavailable pixels, cyan prediction
and search circle, orange peaks. No calibrated probabilities, fluxes,
sensitivity limits or comet identifications are claimed.

The data-dependent source mask can remove real comet emission. The
background model may also absorb diffuse emission; this stage does not
recover it. Larger scales or low coverage bins may have insufficient
controls even at the maximum radius. Synthetic tests validate numerical
behavior, not real-image sensitivity. Injection and recovery must rerun
background estimation and masking on original images in a later sprint.
