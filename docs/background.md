# Background modelling

Install the science extra: python -m pip install -e '.[science,dev]'.

```sh
comettrace background --projection results/projection.json \
  --box-size 128 --output results/background.json \
  --products results/background.fits --preview results/background.png
```

Reads the original hash-matched FITS (override relocated path with --image),
checks HDU/shape and reprojects the predicted position through the FITS WCS.
The original file is not modified. The planar three-channel mean is calculated
from physical scaled values with equal weights, not calibrated luminance.
Raw Bayer mosaics are rejected. Nonfinite pixels and unsigned integer
maximum values are excluded; the latter are not a calibrated saturation test.
There is no instrument coverage mask, so registration borders require
inspection.

Photutils Background2D uses a 128-pixel mesh, 3-box median filter,
3-sigma clipping with median/MAD for five iterations, and a 50-percent
excluded-pixel threshold. The first fit excludes invalid pixels and a
16-pixel radius around the prediction. Pixels exceeding five times
the initial empirical RMS are flagged and dilated three iterations
(default SciPy connectivity); a second fit excludes these sources as well.
A separate mesh measures residual RMS after subtraction, reducing
contamination from large-scale gradients. Sources and protected pixels are
excluded from model estimation, not erased from residual data.
Adjust box size, odd filter size, source threshold, dilation and protection
radius explicitly. A large or diffuse coma can still be absorbed into the
model; no sensitivity claim is made.

Optional multi-extension FITS contains BACKGROUND, RESIDUAL, RMS (float32)
and MASK (uint8), with original celestial WCS including SIP, and source
hash in primary header. BUNIT is retained when supplied. Mask bits:
1 invalid/unsigned maximum, 2 source excluded from model, 4 protected
target, 8 invalid empirical RMS. Bits 2 and 4 alone do NOT invalidate
science pixels. Residual and RMS are NaN for invalid science pixels;
RMS also NaN where nonpositive. Output files use exclusive creation,
but if writing several products fails some may remain.

The optional native-resolution PNG maps residual/RMS from -3 to +8
to 0..255, with invalid pixels black. It is not a detection significance
map, and its intensities must not be used for measurements. The JSON
includes robust global and 32-pixel-radius local summaries for valid
pixels and unmasked sky, mask counts, processing parameters, package
versions and product checksums. No source detection is performed.
The RMS is empirical pixel scatter, not a variance model or calibrated
aperture uncertainty; correlated noise and structured residuals remain.
Synthetic tests use seeded fields with known gradient, compact sources,
target signal and invalid pixels. Real-data validation is separate.

Each full-size 2160 x 3840 multi-extension FITS is about 103 MiB; products
are optional to conserve storage. No network access is required.

Reference: https://photutils.readthedocs.io/en/stable/api/photutils.background.Background2D.html
