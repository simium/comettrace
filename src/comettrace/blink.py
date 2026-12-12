"""Offline visualization of two registered epochs on the same pixel grid."""
import base64
import hashlib
import html
from importlib.metadata import version
import io
import json
import math
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image, ImageDraw

from comettrace.astrometry.projection import project_point
from comettrace.fitsio import sha256_file

MASK_BITS = {"reference_invalid": 1, "moving_unsupported": 2, "outside_training_hull": 4}
EXTENSIONS = ("REF_RESID", "MOV_RESID", "REF_RMS", "MOV_RMS", "MASK")


def crop_bounds(shape, predictions, region="predictions", margin=128):
    if type(margin) is not int or not 0 <= margin <= 1024:
        raise ValueError("Margin must be an integer in [0, 1024]")
    h, w = shape
    if region == "full":
        return (0, 0, w, h)
    if region != "predictions":
        raise ValueError("Unknown blink region")
    for p in predictions:
        x, y = p["x_px"], p["y_px"]
        if not (p["in_frame"] and math.isfinite(x) and math.isfinite(y)
                and -.5 <= x < w-.5 and -.5 <= y < h-.5):
            raise ValueError("Prediction outside reference grid; use --region full")
    xs, ys = [p["x_px"] for p in predictions], [p["y_px"] for p in predictions]
    return (max(0, math.floor(min(xs))-margin),
            max(0, math.floor(min(ys))-margin),
            min(w, math.ceil(max(xs))+margin+1),
            min(h, math.ceil(max(ys))+margin+1))


def render_pixels(reference, moving, ref_rms, mov_rms, mask, *, contrast="normalized",
                  low=-3., high=8.):
    """Same footprint and linear display limits; no photometric calibration."""
    if not (math.isfinite(low) and math.isfinite(high) and low < high):
        raise ValueError("Require finite low < high display bounds")
    if reference.ndim != 2 or any(a.shape != reference.shape for a in (moving, ref_rms, mov_rms, mask)):
        raise ValueError("Aligned map shapes differ")
    if mask.dtype.kind != "u" or np.any(mask & ~np.array(7, dtype=mask.dtype)):
        raise ValueError("Unknown registration mask bits")
    good = ((mask == 0) & np.isfinite(reference) & np.isfinite(moving)
            & np.isfinite(ref_rms) & np.isfinite(mov_rms) & (ref_rms > 0) & (mov_rms > 0))
    if not np.any(good):
        raise ValueError("No jointly valid pixels in selected region")
    if contrast not in ("fixed", "normalized"):
        raise ValueError("Unknown contrast mode")
    # Shared scalar derived from both epochs; fixed mode uses the identical
    # instrumental intensity mapping in both frames.
    shared = float((np.median(ref_rms[good].astype(np.float64)) +
                    np.median(mov_rms[good].astype(np.float64)))/2)
    if not math.isfinite(shared) or shared <= 0:
        raise ValueError("Invalid shared display scale")
    frames, stats = [], []
    for data, rms in ((reference, ref_rms), (moving, mov_rms)):
        values = data[good].astype(np.float64)/(rms[good] if contrast == "normalized" else shared)
        pixels = np.zeros((*data.shape, 3), dtype=np.uint8)
        pixels[~good] = (45, 28, 48)
        pixels[good] = np.rint(np.clip((values-low)/(high-low), 0, 1)*255).astype(np.uint8)[:, None]
        frames.append(Image.fromarray(pixels))
        stats.append({"black_clipped": int(np.count_nonzero(values <= low)),
                      "white_clipped": int(np.count_nonzero(values >= high))})
    return frames, {"contrast": contrast, "low": low, "high": high,
                    "shared_pixel_rms_scale": shared, "joint_valid_pixels": int(good.sum()),
                    "joint_valid_fraction": float(good.mean()), "frame_clipping": stats}


def analyze_blink(registration: Path, *, aligned_path=None, region="predictions",
                  margin=128, contrast="normalized", low=-3., high=8.,
                  interval_ms=700, markers=True):
    if type(interval_ms) is not int or not 100 <= interval_ms <= 5000 or interval_ms % 10:
        raise ValueError("Interval must be 100..5000 ms in steps of 10 (GIF precision)")
    raw = registration.read_bytes()
    source = json.loads(raw)
    if (source["schema_version"] != 1
            or source["algorithm"]["name"] != "wcs_plus_robust_affine_holdout"
            or source["fit"]["status"] != "accepted" or source["mask_bits"] != MASK_BITS):
        raise ValueError("Expected accepted registration with supported mask schema")
    product = source.get("products", {}).get("fits")
    if not product:
        raise ValueError("Aligned FITS product required; rerun register with --products")
    path = Path(aligned_path or product["path"])
    digest = sha256_file(path)
    if digest != product["sha256"]:
        raise ValueError("Aligned FITS SHA-256 mismatch")
    predictions = [source["reference_prediction_on_grid"], source["moving_prediction_on_grid"]]
    shape = tuple(source["grid_shape"])
    if len(shape) != 2 or any(type(n) is not int or n <= 0 for n in shape):
        raise ValueError("Invalid reference grid shape")
    x0, y0, x1, y1 = crop_bounds(shape, predictions, region, margin)
    with fits.open(path, mode="readonly", memmap=True) as hdul:
        hdul.verify("exception")
        if tuple(h.name for h in hdul) != ("PRIMARY", *EXTENSIONS):
            raise ValueError("Unexpected aligned FITS HDU layout")
        if (hdul[0].header.get("REFSHA") != source["reference_maps"]["sha256"]
                or hdul[0].header.get("MOVSHA") != source["moving_maps"]["sha256"]):
            raise ValueError("Aligned source map identity mismatch")
        for h in hdul:
            if h.verify_checksum() != 1 or h.verify_datasum() != 1:
                raise ValueError("Invalid or missing FITS checksum")
        ref_wcs = WCS(hdul["REF_RESID"].header, naxis=2)
        ref_header = ref_wcs.to_header(relax=True)
        for name in EXTENSIONS:
            if hdul[name].shape != shape:
                raise ValueError("Aligned grid dimensions mismatch")
            if WCS(hdul[name].header, naxis=2).to_header(relax=True) != ref_header:
                raise ValueError("Aligned extensions have different celestial WCS")
        for p in predictions:
            actual = project_point(ref_wcs, p, shape[1], shape[0])
            if math.hypot(actual["x_px"]-p["x_px"], actual["y_px"]-p["y_px"]) > .001:
                raise ValueError("Prediction does not match aligned WCS")
        arrays = [hdul[n].data[y0:y1, x0:x1] for n in EXTENSIONS]
        frames, stats = render_pixels(*arrays, contrast=contrast, low=low, high=high)
        points = []
        for p in predictions:
            ix, iy = math.floor(p["x_px"]+.5), math.floor(p["y_px"]+.5)
            in_grid = 0 <= ix < shape[1] and 0 <= iy < shape[0]
            points.append({**p, "crop_x_px": p["x_px"]-x0, "crop_y_px": p["y_px"]-y0,
                           "joint_valid": bool(in_grid and hdul["MASK"].data[iy, ix] == 0)})
    report = {"schema_version": 1, "source_registration_sha256": hashlib.sha256(raw).hexdigest(),
              "aligned_maps": {"path": str(path), "sha256": digest}, "targetname": source["targetname"],
              "region": region, "crop": {"x0": x0, "y0": y0, "x1_exclusive": x1,
                                         "y1_exclusive": y1, "width": x1-x0, "height": y1-y0},
              "predictions": points, "interval_ms": interval_ms, "markers_default": markers,
              "display": stats, "algorithm": {"name": "registered_two_epoch_blink",
                  "pillow_version": version("Pillow"), "numpy_version": version("numpy")},
              "flags": list(dict.fromkeys(source["flags"] + [
                  "visualization_not_measurement", "predictions_not_detections",
                  "display_normalization_not_photometric_matching",
                  "no_psf_matching_or_difference_imaging"]))}
    return report, frames


def _markers(draw, report, *, dy=0):
    for p, color in zip(report["predictions"], ((0, 255, 220), (255, 190, 60))):
        x, y = p["crop_x_px"], p["crop_y_px"]+dy
        if p["in_frame"]:
            draw.ellipse((x-8, y-8, x+8, y+8), outline=color, width=1)


def write_gif(path: Path, frames, report):
    # Identical native image grid and fixed header size in both epochs.
    # Shared palette avoids adaptive palette flicker between frames.
    palette = Image.new("P", (1, 1))
    colors = [v for i in range(250) for v in (round(i*255/249),)*3]
    colors += [45,28,48, 0,255,220, 255,190,60, 18,22,27, 255,255,255, 0,0,0]
    palette.putpalette(colors)
    rendered = []
    for i, frame in enumerate(frames):
        image = Image.new("RGB", (max(frame.width, 240), frame.height+22), (18,22,27))
        image.paste(frame, (0,22))
        draw = ImageDraw.Draw(image)
        if report["markers_default"]:
            _markers(draw, report, dy=22)
        p = report["predictions"][i]
        draw.text((4,4), ("REF " if i == 0 else "MOV ")+p["epoch_utc"][:19]+" UTC", fill="white")
        rendered.append(image.quantize(palette=palette, dither=Image.Dither.NONE))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        rendered[0].save(stream, format="GIF", save_all=True, append_images=rendered[1:],
                         duration=report["interval_ms"], loop=0, disposal=2, optimize=False)


def _png_uri(frame):
    buffer = io.BytesIO()
    frame.save(buffer, format="PNG")
    return "data:image/png;base64,"+base64.b64encode(buffer.getvalue()).decode("ascii")


def write_html(path: Path, frames, report):
    """Self-contained viewer, no fetches, external assets or libraries."""
    title = html.escape(str(report["targetname"]))
    w, h = frames[0].size
    images = "\n".join(
        f'<img id="frame{i}" class="epoch" src="{_png_uri(frame)}" alt="Registered epoch {i+1}"'
        + ('' if i == 0 else ' hidden') + '>'
        for i, frame in enumerate(frames))
    labels = [html.escape(p["epoch_utc"]+" UTC ("+p["epoch_status"]+")")
              for p in report["predictions"]]
    marks = "".join(
        f'<circle cx="{p["crop_x_px"]+.5:.8f}" cy="{p["crop_y_px"]+.5:.8f}" r="8" '
        f'stroke="{color}" fill="none" stroke-width="1.5"/>'
        for p,color in zip(report["predictions"], ("#00ffdc","#ffbe3c")) if p["in_frame"])
    checked = "checked" if report["markers_default"] else ""
    hide = "" if report["markers_default"] else "hidden"
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>CometTrace blink - {title}</title>
<style>
body{{font:16px system-ui,sans-serif;background:#14181e;color:#eee;margin:16px}}
button,input{{font:inherit}} button{{padding:6px 12px}} label{{display:inline-flex;align-items:center;gap:6px}}
.controls{{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin:12px 0}}
#viewport{{overflow:auto;max-height:76vh;border:1px solid #444;background:#090b0e}}
#stage{{position:relative;width:{w}px;height:{h}px}} .epoch,svg{{position:absolute;inset:0;width:100%;height:100%;image-rendering:pixelated}}
svg{{pointer-events:none}} [hidden]{{display:none!important}}
small{{color:#bbb}} .ref{{color:#00ffdc}} .mov{{color:#ffbe3c}}
</style></head><body>
<h1>CometTrace blink: {title}</h1>
<p>Relative alignment; display only. <span class="ref">Reference prediction</span> /
<span class="mov">Moving prediction</span>. Purple = unavailable joint coverage.</p>
<div class="controls">
<button id="play" type="button">Play</button><button id="switch" type="button">Switch epoch</button>
<label>Interval <input id="speed" type="range" min="100" max="5000" step="10" value="{report["interval_ms"]}"><output id="ms">{report["interval_ms"]} ms</output></label>
<label>Zoom <input id="zoom" type="range" min="25" max="400" step="25" value="100"><output id="pct">100%</output></label>
<label><input id="markers" type="checkbox" {checked}> Predictions</label>
</div>
<p id="epoch"><span id="label0">{labels[0]}</span><span id="label1" hidden>{labels[1]}</span></p>
<div id="viewport"><div id="stage">{images}
<svg id="overlay" viewBox="0 0 {w} {h}" {hide}>{marks}</svg></div></div>
<p><small>Space: play/pause. Left/right: switch while paused. Scroll to pan when zoomed.
Contrast: {html.escape(report["display"]["contrast"])}; crop origin ({report["crop"]["x0"]}, {report["crop"]["y0"]}).
Brightness changes may reflect noise, PSF, transparency or display normalization, not motion.</small></p>
<script>
"use strict";
const byId=id=>document.getElementById(id);
let index=0, timer=null;
function show(i){{index=i; for(let j=0;j<2;j++){{byId("frame"+j).hidden=j!==i;byId("label"+j).hidden=j!==i;}}}}
function stop(){{if(timer!==null)clearInterval(timer);timer=null;byId("play").textContent="Play";}}
function start(){{stop();timer=setInterval(()=>show(1-index),Number(byId("speed").value));byId("play").textContent="Pause";}}
byId("play").onclick=()=>timer===null?start():stop();
byId("switch").onclick=()=>{{stop();show(1-index);}};
byId("speed").oninput=()=>{{byId("ms").value=byId("speed").value+" ms";if(timer!==null)start();}};
byId("zoom").oninput=()=>{{const z=Number(byId("zoom").value)/100;byId("stage").style.width=({w}*z)+"px";byId("stage").style.height=({h}*z)+"px";byId("pct").value=byId("zoom").value+"%";}};
byId("markers").onchange=()=>byId("overlay").toggleAttribute("hidden",!byId("markers").checked);
document.addEventListener("keydown",e=>{{if(["INPUT","BUTTON","SELECT","TEXTAREA"].includes(e.target.tagName))return;
if(e.code==="Space"){{e.preventDefault();timer===null?start():stop();}}
else if(e.key==="ArrowLeft"||e.key==="ArrowRight"){{e.preventDefault();stop();show(1-index);}}}});
</script></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(document)
