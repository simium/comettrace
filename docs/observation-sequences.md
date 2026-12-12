# Observation sequence analysis

```sh
comettrace sequence results/inspection.json --output results/sequence.json
```

The input must be a complete schema-1 inspection report for one explicitly selected
acquisition, with individual exposures and at most one stack. No automatic grouping,
FITS pixel access or network operations occur. For multiple sessions, inspect each
session independently. Duplicates, missing time scales, unknown observation types,
and partial inspections are rejected.

Time arithmetic uses Astropy Time and TimeDelta with relative offsets in seconds.
Nominal exposure spans use DATE-OBS plus EXPTIME; the recorded DATE-EXP span is
reported separately because its semantics are not verified. Long intervals refer
to start-to-start cadence, not idle time; threshold defaults to 25 seconds and
can be changed with --long-interval-s.

The exposure-duration-weighted mean of individual effective epochs is a property
of the selected sequence, not necessarily the epoch of an externally made stack.
A provisional candidate stack epoch is exported only when the count, summed
exposure, spatial dimensions and final DATE-OBS are consistent and candidate
exposures do not overlap. These are conservative compatibility checks, not
evidence of actual inclusion, target identity, per-pixel coverage or stack weights.
Different dimensions or a different stack timestamp may be legitimate; those cases
remain inconclusive. The stack effective epoch and uncertainty remain null.
Assumptions from the inspection report are propagated. No uncertainties are fabricated.

The source report SHA-256 and ordered member paths and hashes preserve provenance.
JSON reports do not overwrite existing files. Exit 3 indicates input/output error;
an inconclusive membership assessment is a successful scientific result (exit 0).

Reference: https://docs.astropy.org/en/stable/time/
