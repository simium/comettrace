"""Paired, deterministic injection experiments on original stacked image pixels."""
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from comettrace.astrometry.projection import project_point
from comettrace.background import analysis_plane, model_background, INVALID, BAD_RMS, SOURCE
from comettrace.detection import detect_sources
from comettrace.diffuse import analyze_scales
from comettrace.fitsio import sha256_file
from comettrace.vetting import MASK_SCHEMA

# Gaussian standard deviations in detector pixels; angle from +x toward +y.
PROFILES = {"compact": (1.5, 1.5, 0.), "diffuse": (8., 8., 0.),
            "elongated": (12., 4., 30.)}


def gaussian_patch(shape, x, y, profile, peak):
    """Finite four-sigma elliptical support, sampled at pixel centers."""
    major, minor, angle = PROFILES[profile]
    radius = math.ceil(4*major)
    x0, x1 = math.floor(x)-radius, math.floor(x)+radius+2
    y0, y1 = math.floor(y)-radius, math.floor(y)+radius+2
    if x0 < 0 or y0 < 0 or x1 > shape[1] or y1 > shape[0]:
        raise ValueError("Injection profile extends outside image")
    yy, xx = np.mgrid[y0:y1, x0:x1]
    a = math.radians(angle)
    u = (xx-x)*math.cos(a)+(yy-y)*math.sin(a)
    v = -(xx-x)*math.sin(a)+(yy-y)*math.cos(a)
    r2 = (u/major)**2+(v/minor)**2
    patch = np.where(r2 <= 16, peak*np.exp(-.5*r2), 0.)
    return (slice(y0, y1), slice(x0, x1)), patch


def trial_positions(x, y, trials, seed, radius):
    rng = np.random.default_rng(seed)
    points = [(float(x), float(y))]
    for _ in range(trials-1):
        a = rng.uniform(0, 2*np.pi)
        r = radius*np.sqrt(rng.uniform())
        points.append((float(x+r*np.cos(a)), float(y+r*np.sin(a))))
    return points


def _validate_options(profiles, amplitudes, trials, seed, position_radius,
                      compact_control_radius, diffuse_control_radius, threshold):
    if not profiles or len(set(profiles)) != len(profiles) or any(p not in PROFILES for p in profiles):
        raise ValueError("Select distinct supported injection profiles")
    if (not amplitudes or len(amplitudes) > 10 or len(set(amplitudes)) != len(amplitudes)
            or any(not math.isfinite(a) or not 0 < a <= 100 for a in amplitudes)):
        raise ValueError("Select 1 to 10 distinct peak RMS multipliers in (0, 100]")
    if type(trials) is not int or not 1 <= trials <= 20:
        raise ValueError("Trials must be in [1, 20]")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an unsigned 32-bit integer")
    if not math.isfinite(position_radius) or not 0 < position_radius <= 128:
        raise ValueError("Position radius must be in (0, 128]")
    if not math.isfinite(compact_control_radius) or not 100 <= compact_control_radius <= 1024:
        raise ValueError("Compact control radius must be in [100, 1024]")
    if not math.isfinite(diffuse_control_radius) or not 201 <= diffuse_control_radius <= 1024:
        raise ValueError("Diffuse control radius must be in [201, 1024]")
    if not math.isfinite(threshold) or not 0 < threshold <= 100:
        raise ValueError("Threshold must be in (0, 100]")


def _local_maps(products, x, y, radius):
    h, w = products.residual.shape
    r = math.ceil(radius)
    x0, x1 = max(0, math.floor(x)-r), min(w, math.floor(x)+r+2)
    y0, y1 = max(0, math.floor(y)-r), min(h, math.floor(y)+r+2)
    area = np.s_[y0:y1, x0:x1]
    return (products.residual[area], products.rms[area], products.mask[area]), x-x0, y-y0


def _compact_evidence(products, x, y, control_radius, threshold):
    arrays, cx, cy = _local_maps(products, x, y, control_radius)
    result = detect_sources(*arrays, x=cx, y=cy, search_radius=64.,
                            control_radius=control_radius, scales=(1., 2.),
                            threshold=threshold, max_candidates=200)
    available = []
    data, rms, mask = arrays
    ix, iy = math.floor(cx+.5), math.floor(cy+.5)
    valid = np.isfinite(data) & np.isfinite(rms) & (rms > 0) & ((mask & (INVALID | BAD_RMS)) == 0)
    for cal in result["calibrations"]:
        r = cal["support_radius_px"]
        if (cal["status"] == "ok" and r <= ix < valid.shape[1]-r
                and r <= iy < valid.shape[0]-r and valid[iy-r:iy+r+1, ix-r:ix+r+1].all()):
            available.append(cal["sigma_px"])
    return {"available_scales": available,
            "peaks": [{"distance_px": c["distance_from_prediction_px"],
                       "score": c["empirical_score"], "sigma_px": c["scale_sigma_px"]}
                      for c in result["candidates"]],
            "truncated": result["candidate_count_before_limit"] > len(result["candidates"]),
            "forced_apertures": result["forced_apertures"]}


def _diffuse_evidence(products, x, y, control_radius, threshold):
    arrays, cx, cy = _local_maps(products, x, y, control_radius)
    scales, _ = analyze_scales(*arrays, x=cx, y=cy, scales=(4., 8., 12.),
                               search_radius=64., control_radius=control_radius,
                               min_coverage=.6, threshold=threshold, max_peaks=30)
    return {"available_scales": [s["sigma_px"] for s in scales if s["forced"]["status"] == "ok"],
            "peaks": [{"distance_px": p["distance_from_prediction_px"],
                       "score": p["empirical_score"], "sigma_px": s["sigma_px"]}
                      for s in scales for p in s["peaks"]],
            "truncated": any(s["peak_count_before_limit"] > len(s["peaks"]) for s in scales),
            "forced_scales": [{"sigma_px": s["sigma_px"], **s["forced"]} for s in scales]}


def _match(evidence, radius, common_scales):
    matches = [p for p in evidence["peaks"] if p["distance_px"] <= radius
               and p["sigma_px"] in common_scales]
    return max(matches, key=lambda p: p["score"]) if matches else None


def recovery_outcome(baseline, injected, radius):
    # Compare only scales calibrated at the trial center in both runs.
    common = sorted(set(baseline["available_scales"]) & set(injected["available_scales"]))
    before, after = _match(baseline, radius, common), _match(injected, radius, common)
    if not common or baseline["truncated"] or injected["truncated"]:
        status = "indeterminate"
    elif before is not None:
        status = "baseline_confused"
    elif after is not None:
        status = "recovered"
    else:
        status = "not_recovered"
    return {"status": status, "common_scales": common, "baseline_match": before,
            "injected_match": after, "match_radius_px": radius}


def summarize_trials(rows):
    groups = {}
    for row in rows:
        key = (row["profile"], row["peak_rms"])
        counts = groups.setdefault(key, {"profile": key[0], "peak_rms": key[1],
                                       "recovered": 0, "not_recovered": 0,
                                       "baseline_confused": 0, "indeterminate": 0})
        counts[row["outcome"]["status"]] += 1
    for counts in groups.values():
        n = counts["recovered"] + counts["not_recovered"]
        counts["evaluable_trials"] = n
        counts["total_trials"] = n+counts["baseline_confused"]+counts["indeterminate"]
        counts["conditional_recovery_fraction"] = counts["recovered"]/n if n else None
    return list(groups.values())


def run_experiment(plane, invalid, *, x, y, background_options, profiles=("compact", "diffuse", "elongated"),
                   amplitudes=(.5, 2., 8.), trials=2, seed=42, position_radius=48.,
                   compact_control_radius=384., diffuse_control_radius=960., threshold=5.):
    _validate_options(profiles, amplitudes, trials, seed, position_radius,
                      compact_control_radius, diffuse_control_radius, threshold)
    points = trial_positions(x, y, trials, seed, position_radius)
    # Reject clipped injection supports before any expensive processing.
    for tx, ty in points:
        for profile in profiles:
            gaussian_patch(plane.shape, tx, ty, profile, 1.)
    rows, baselines = [], []
    for index, (tx, ty) in enumerate(points):
        options = dict(background_options, x=tx, y=ty)
        base = model_background(plane, invalid, **options)
        ix, iy = math.floor(tx+.5), math.floor(ty+.5)
        local_rms = float(base.rms[iy, ix])
        methods = {"compact" if p == "compact" else "diffuse" for p in profiles}
        def measure(products, method):
            if method == "compact":
                return _compact_evidence(products, tx, ty, compact_control_radius, threshold)
            return _diffuse_evidence(products, tx, ty, diffuse_control_radius, threshold)
        evidence = {m: measure(base, m) for m in sorted(methods)}
        baselines.append({"trial": index, "x_px": tx, "y_px": ty,
                          "local_pixel_rms": local_rms if math.isfinite(local_rms) else None,
                          "evidence": evidence})
        for profile in profiles:
            method = "compact" if profile == "compact" else "diffuse"
            radius = 3. if method == "compact" else 8.
            for multiplier in amplitudes:
                row = {"trial": index, "profile": profile, "peak_rms": multiplier,
                       "method": method, "x_px": tx, "y_px": ty}
                if not math.isfinite(local_rms) or local_rms <= 0:
                    row["outcome"] = {"status": "indeterminate", "reason": "invalid_baseline_rms"}
                    rows.append(row)
                    continue
                peak = local_rms*multiplier
                region, patch = gaussian_patch(plane.shape, tx, ty, profile, peak)
                valid = ~invalid[region] & np.isfinite(plane[region])
                injected = plane.copy()
                injected[region] += np.where(valid, patch, 0).astype(plane.dtype)
                actual = injected[region].astype(np.float64)-plane[region].astype(np.float64)
                actual = np.where(valid, actual, 0.)
                nominal_flux = float(patch.sum())
                injected_flux = float(actual.sum())
                products = model_background(injected, invalid, **options)
                del injected
                # Difference from the paired baseline, including any background-model response.
                usable = valid & (patch > 0) & np.isfinite(base.residual[region]) & np.isfinite(products.residual[region])
                denom = float(actual[usable].sum())
                delta = float((products.residual[region][usable].astype(np.float64)-
                               base.residual[region][usable]).sum())
                keep = usable & ((products.mask[region] & (INVALID | BAD_RMS | SOURCE)) == 0)
                recovered_evidence = measure(products, method)
                row.update(peak_pixel_value=peak, nominal_profile_sum=nominal_flux,
                           injected_sum=injected_flux, valid_injection_fraction=injected_flux/nominal_flux,
                           paired_residual_retention=delta/denom if denom > 0 else None,
                           diffuse_mask_transmitted_fraction=float(actual[keep].sum())/injected_flux
                               if injected_flux > 0 else None,
                           evidence=recovered_evidence,
                           outcome=recovery_outcome(evidence[method], recovered_evidence, radius))
                if injected_flux <= 0:
                    row["outcome"]["status"] = "indeterminate"
                    row["outcome"]["reason"] = "no_representable_injection"
                rows.append(row)
                del products
        del base
    return baselines, rows


def analyze_injection(background: Path, *, image_path=None, profiles=("compact", "diffuse", "elongated"),
                      amplitudes=(.5, 2., 8.), trials=2, seed=42, position_radius=48.,
                      compact_control_radius=384., diffuse_control_radius=960., threshold=5.):
    _validate_options(profiles, amplitudes, trials, seed, position_radius,
                      compact_control_radius, diffuse_control_radius, threshold)
    raw = background.read_bytes()
    source = json.loads(raw)
    algorithm = source["algorithm"]
    if (source["schema_version"] != 1 or algorithm["name"] != "photutils_background2d_two_pass"
            or source["mask_bits"] != MASK_SCHEMA):
        raise ValueError("Unsupported background schema")
    info, point = source["image"], source["prediction"]
    if not point["in_frame"]:
        raise ValueError("Prediction outside image")
    path = Path(info["path"]) if image_path is None else Path(image_path)
    digest = sha256_file(path)
    if digest != info["sha256"]:
        raise ValueError("Original FITS SHA-256 mismatch")
    index = info["hdu_index"]
    if type(index) is not int or index < 0:
        raise ValueError("Invalid image HDU")
    with fits.open(path, mode="readonly", memmap=False, uint=True) as hdul:
        hdul.verify("exception")
        if index >= len(hdul) or not isinstance(hdul[index], (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU)):
            raise ValueError("Selected HDU is not an image")
        hdu = hdul[index]
        header = hdu.header.copy()
        if hdu.data is None or list(hdu.data.shape) != info["shape"]:
            raise ValueError("Original FITS shape mismatch")
        plane, invalid, layout = analysis_plane(hdu.data, header)
    if plane.shape != (info["height"], info["width"]) or layout != info["analysis_layout"]:
        raise ValueError("Original FITS analysis layout mismatch")
    projected = project_point(WCS(header, naxis=2), point, info["width"], info["height"])
    x, y = projected["x_px"], projected["y_px"]
    if not projected["in_frame"] or math.hypot(x-point["x_px"], y-point["y_px"]) > .001:
        raise ValueError("Prediction does not match original WCS")
    options = dict(box_size=algorithm["box_size_px"], filter_size=algorithm["filter_size_boxes"],
                   source_sigma=algorithm["source_threshold_sigma"],
                   dilation=algorithm["source_dilation_iterations"],
                   protect_radius=algorithm["target_protection_radius_px"])
    baselines, rows = run_experiment(
        plane, invalid, x=x, y=y, background_options=options, profiles=profiles,
        amplitudes=amplitudes, trials=trials, seed=seed, position_radius=position_radius,
        compact_control_radius=compact_control_radius, diffuse_control_radius=diffuse_control_radius,
        threshold=threshold)
    return {"schema_version": 1, "source_background_sha256": hashlib.sha256(raw).hexdigest(),
            "image": {**info, "path": str(path)}, "targetname": source["targetname"], "prediction": point,
            "algorithm": {"name": "paired_stack_gaussian_injection",
                          "profiles": {p: dict(zip(("major_sigma_px", "minor_sigma_px", "angle_deg"),
                                                   PROFILES[p])) for p in profiles},
                          "amplitudes_peak_local_rms": list(amplitudes), "trials_per_profile_amplitude": trials,
                          "seed": seed, "position_radius_px": position_radius, "threshold": threshold,
                          "compact_control_radius_px": compact_control_radius,
                          "diffuse_control_radius_px": diffuse_control_radius,
                          "search_radius_px": 64, "background_options": options,
                          "numpy_version": version("numpy"), "scipy_version": version("scipy"),
                          "astropy_version": version("astropy"), "photutils_version": version("photutils")},
            "baselines": baselines, "trials": rows, "summary": summarize_trials(rows),
            "flags": list(source["flags"])+[
                "synthetic_stack_plane_injection_not_raw_exposure_simulation",
                "no_added_source_shot_noise_or_detector_clipping",
                "gaussian_models_not_physical_comet_comae",
                "baseline_sky_may_contain_real_sources",
                "trial_positions_not_independent",
                "conditional_recovery_not_calibrated_completeness",
                "no_photometric_zero_point", "no_comet_identifications"]}
