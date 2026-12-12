# Cross-night candidate vetting (experimental)

```sh
comettrace vet --detection results/detection.json \
  --reference results/reference-background.json \
  --output results/vetted.json --montage results/vetted.png
```

The detection report and reference background report must refer to the
same target, different original images and distinct epochs. The reference
search uses the full reference FITS maps, not just its comet-centered
candidate list. Both products are hash/checksum checked; --detection-maps
and --reference-maps can relocate them. Candidate sky coordinates are
checked against the detection WCS. No network or original modifications.

A candidate's ICRS coordinates are projected into the reference WCS.
A fixed Gaussian sigma of 1 reference pixel is calibrated against disjoint
clean-sky controls within a 256-pixel radius, excluding a central region
of at least 12 pixels. The search uses local maxima within a 3-reference-
pixel match radius and empirical score threshold of 5. These defaults
are engineering heuristics, not measured astrometric errors or calibrated
probabilities. The input detection may have used other scales; reference
sensitivity is not matched. Only valid residual pixels are used for source
evidence; estimation exclusion bits do not hide sources. At least 100
valid controls and positive MAD are required.

Classifications:
- stationary_source_compatible: one matching reference peak with complete
  match coverage and centroid within radius, away from the reference
  prediction's protected region. Not proof of stationarity.
- ambiguous_match: multiple peaks, partial coverage with a peak, centroid
  outside the radius, or proximity to the reference comet prediction.
- no_reference_counterpart: no qualifying peak in a fully covered,
  calibrated reference region. Not evidence of motion or equal sensitivity.
- insufficient_reference_sensitivity: unavailable calibration or incomplete
  match footprint without a qualifying peak.
- outside_reference_coverage / reference_projection_failed: geometric
  or numerical failure.

The JSON retains every original candidate, its approximate positive-residual
second moments in a 5-pixel aperture, reference calibration, forced filter
score, and all qualifying reference peaks with sky positions. Moment widths
and axis ratio are descriptive and not PSF fits or reliable coma parameters;
no photometric calibration or error bars are implied. The optional montage
shows two native-grid stamps per candidate enlarged 3x, cyan expected
position and orange matched reference peaks. The panels are not registered
or rotated to match; use WCS-derived offsets rather than visual alignment.

WCS solutions remain independently unverified. No relative registration,
catalogue matching, flux matching, motion confirmation or automatic
candidate rejection is performed. Retain all classifications for review.
Run in both epoch directions to inspect different source populations.
Synthetic tests cover stationary, absent, ambiguous and masked sources,
rotated WCS, input integrity and exclusive output creation.
