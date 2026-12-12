# Registered blink comparison

```sh
comettrace blink --registration results/registration.json \
  --region predictions --interval-ms 700 --output results/blink.gif \
  --html results/blink.html --report results/blink.json
```

Reads the accepted registration report and its existing aligned FITS.
Verifies SHA-256, FITS checksums, source map identity, dimensions, common
WCS and predicted coordinates. Use --aligned to relocate the product.
No network, no original changes, no additional dependencies.

The default crop contains both predicted positions plus a 128-pixel
margin, clipped to the common reference grid. Use --region full for
the entire grid. Both epochs use exactly the same crop and joint valid
mask; purple pixels indicate missing coverage. Native pixel values are
converted only for display. GIF includes an epoch header above each
frame (and right padding for crops narrower than 240 px), a shared
palette, and loops at the requested interval (100..5000 ms, multiples
of 10). Both prediction markers remain fixed across epochs, cyan for
reference and orange for moving. --no-markers removes them from GIF
and sets the HTML initial toggle off.

Normalized contrast (default) divides each residual by its own local
empirical pixel RMS map before applying common linear limits -3..8.
Fixed contrast instead uses one scalar (mean of the two median RMS
values in the joint crop) for both images, preserving a common
instrumental intensity mapping. --low and --high change display limits.
Neither mode is photometric or PSF matching. Brightness flicker may be
unrelated to motion. The registered moving RMS is not a propagated
uncertainty. Output is visualization only.

The standalone HTML embeds two lossless PNGs, starts paused, and offers
manual epoch switching, play/pause, interval, zoom/scroll and marker
toggle. No server, network or external scripts required. Space toggles
play, arrows switch epochs while paused (outside input controls).
Use --report to write JSON with crop origin, display limits, mask
coverage, predictions and output hashes. Without --report the JSON is
printed. Output paths are exclusive; a failure writing later products
may leave earlier ones. Synthetic tests validate moving-source
visibility, stationary pixels, mask consistency, GIF timing and
provenance. Browser interaction and real data require manual validation.

No comet identification, calibrated sensitivity or difference imaging
is performed.
