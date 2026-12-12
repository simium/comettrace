# JPL Horizons predictions

```sh
comettrace ephemeris --comet "C/2025 K1" --sequence results/sequence.json \
  --config config/observatory.local.toml --allow-provisional-epoch \
  --fetch --output results/ephemeris.json
```

By default this command reads a local cache only. --fetch explicitly authorizes
sending the observer coordinates and observation epochs to JPL on a cache miss;
it overrides the example config's offline preference for this invocation.
No FITS images or local paths are sent. The query requires a latitude, east-positive
longitude and height in metres above the reference ellipsoid (converted to km);
no default location is supplied. Height above sea level is only an approximation
to ellipsoidal height; record any such approximation separately.

Use an exact comet designation. Automatic closest-apparition and parent-only
selection are disabled. Horizons ambiguity errors must be resolved by explicitly
choosing the fragment designation and, if required, --record with the current
record number listed by Horizons. Record numbers are not stable identifiers.
Returned target names are checked against the requested designation.

One request contains up to 60 distinct UTC epochs, including each frame midpoint
and the stack epoch. Unconfirmed stack epochs require --allow-provisional-epoch.
The returned JD is checked to within 1 ms of each requested epoch; this tolerance
is not a physical timing uncertainty. Predictions use quantity 1 (astrometric
ICRF RA/DEC), quantity 3 (apparent of-date rates; RA includes cos(dec)), and
quantity 36 (formal three-sigma uncertainties). Missing optional values remain
null. Motion position angle is east of north and refers to apparent rates,
not the derivative of astrometric coordinates.

Cache entries store normalized rows, query parameters, URL, retrieval time,
astroquery version and a checksum, not the complete raw Horizons response.
Cache hits do not refresh orbit solutions; use a different cache directory to
retrieve a new solution deliberately. The report retains the sequence digest,
input flags and per-observation epoch provenance. Reports and caches contain
private coordinates and observation times; keep both outside version control.
No detection, WCS projection or orbital identification from images is performed.

References:
- https://ssd.jpl.nasa.gov/horizons/manual.html
- https://docs.astropy.org/projects/astroquery/en/stable/api/astroquery.jplhorizons.HorizonsClass.html
