# CometTrace

Open-source ephemeris-guided measurement of known comets in astronomical FITS images.

**Status:** development preview; ephemeris-guided source detection, vetting and relative registration. No confirmed comet detection.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev,science]'
comettrace --help
pytest
comettrace inspect observations/ --format json --output results/inspection.json
```

See [FITS inspection](docs/fits-inspection.md) for limitations and timing assumptions.

Predictions are never detections. Preserve original FITS files, distinguish observation and prediction, and require explicit network access. Keep local observatory configuration and observations out of Git. See docs for proposed scientific contracts.

### Background modelling

See [background modelling](docs/background.md) for the offline `background` command and optional FITS products.

### Guided detection

See [experimental guided detection](docs/detection.md) for the offline `detect` command, empirical filter scores and forced aperture measurements.

### Cross-night candidate vetting

See [cross-night vetting](docs/vetting.md) for the offline `vet` command and conservative reference-counterpart classifications.

### Experimental diffuse emission search

See [diffuse detection](docs/diffuse.md) for masked filtering and coverage-stratified empirical calibration.

### Synthetic source injection

See [paired injection experiments](docs/injection.md) for the offline `inject` command and its interpretation limits.

### Relative registration

See [star registration](docs/registration.md) for the offline `register` command, holdout checks and aligned FITS products.

### Registered blink comparison

See [blink comparison](docs/blink.md) for offline GIF and standalone HTML viewers of two registered observations.

### Experimental difference imaging

See [difference imaging](docs/difference.md) for the offline `difference` command, relative flux and Gaussian PSF matching, and held-out subtraction checks.

### Comet-centered nightly stacking

See [comet-centered stacking](docs/cometstack.md) for the offline `cometstack` command and paired empirical aperture measurements.

### Signed difference stacking

See [signed difference stacking](docs/signedstack.md) for the offline `signedstack` command and paired-control diagnostics.
