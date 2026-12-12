# Stack timing diagnostics

Sequence reports now include nominal_overlap_count and nominal_overlaps
with the adjacent filenames, nominal overlap duration and signed
recorded DATE-EXP overlap (null if unavailable). A negative recorded
overlap is a gap. These are timestamp relationships, not physical
proof of simultaneous integration.

The stack timestamp_diagnostics object compares its DATE-OBS to the
first and last exposure starts, last nominal end and recorded DATE-EXP,
and the median start cadence after the last exposure. Reference matches
use 1 microsecond; next-cadence compatibility uses an explicitly
reported 0.1 second diagnostic tolerance. This heuristic does not
establish an exposure was acquired or included. Multiple matches are
retained; relationship is the first matching reference in the listed
priority (last start, first start, nominal end, recorded DATE-EXP,
next cadence). Missing timestamps or time scales remain unknown.

Membership criteria are unchanged. No timestamp anomaly is automatically
accepted and no provisional stack epoch is assigned to inconclusive stacks.
The new fields are additive in schema version 1. Existing inspection JSON
can be reanalyzed without reading FITS images or changing existing reports.

To request predictions for individual frames only:

```sh
comettrace ephemeris --comet "C/2025 K1" --sequence results/sequence.json \
  --frames-only --fetch --output results/frame-ephemeris.json
```

This explicitly omits stack predictions, retains input timing flags and
adds omission flags. It is mutually exclusive with --allow-provisional-epoch.
Offline behavior is unchanged; different epoch sets use distinct cache
keys. A frame-only report cannot be passed to stack projection. Individual
frame predictions do not resolve missing WCS or timing ambiguity.

The tolerance is a diagnostic design choice, not a measured camera
clock uncertainty. Synthetic tests cover matching timestamps, delayed
metadata, unknown timestamps and small nominal overlaps. No private
observations are committed.
