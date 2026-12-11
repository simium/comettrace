# Proposed conventions

- Topocentric astrometric ICRF positions from Horizons quantity 1; transform to the WCS frame.
- UTC observation epochs using Astropy Time; distinguish integrated exposure from acquisition span.
- Zero-based x,y pixel coordinates; arrays indexed y,x.
- Missing uncertainties remain unknown. Horizons formal 3-sigma values require explicit conversion.
- WCS round trips establish internal consistency only.
- Predictions and measured photocentres are separate records.

References: https://ssd.jpl.nasa.gov/horizons/manual.html ; https://docs.astropy.org/en/stable/wcs/ ; https://astroquery.readthedocs.io/en/latest/jplhorizons/jplhorizons.html
