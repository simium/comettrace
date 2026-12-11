# CometTrace

Open-source ephemeris-guided measurement of known comets in astronomical FITS images.

**Status:** bootstrap only. No scientific commands are implemented or validated.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev,science]'
comettrace --help
pytest
```

Predictions are never detections. Preserve original FITS files, distinguish observation and prediction, and require explicit network access. Keep local observatory configuration and observations out of Git. See docs for proposed scientific contracts.
