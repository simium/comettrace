"""Relative star registration on a reference celestial pixel grid."""
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs.utils import pixel_to_skycoord, skycoord_to_pixel
from PIL import Image, ImageDraw
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree, ConvexHull, QhullError

from comettrace.astrometry.projection import project_point
from comettrace.fitsio import sha256_file
from comettrace.vetting import _maps, _valid, MASK_SCHEMA

REF_INVALID = 1
MOV_INVALID = 2
OUTSIDE_HULL = 4


@dataclass(slots=True)
class AlignedMaps:
    reference: np.ndarray
    moving: np.ndarray
    reference_rms: np.ndarray
    moving_rms: np.ndarray
    mask: np.ndarray


def extract_stars(data, rms, mask, *, x, y, exclude_radius=64., threshold=12.,
                  tile_size=256, per_tile=64):
    """Spatially distributed compact peaks; descriptive centroids, not PSF fits."""
    if data.ndim != 2 or data.shape != rms.shape or data.shape != mask.shape:
        raise ValueError("Invalid registration map shapes")
    if mask.dtype.kind != "u" or np.any(mask & ~np.array(15, dtype=mask.dtype)):
        raise ValueError("Unknown input quality mask bits")
    valid = _valid(data, rms, mask)
    scores = np.full(data.shape, -np.inf, dtype=np.float32)
    np.divide(data, rms, out=scores, where=valid)
    complete = maximum_filter((~valid).astype(np.uint8), size=9, mode="constant", cval=1) == 0
    yy, xx = np.ogrid[:data.shape[0], :data.shape[1]]
    outside = (xx-x)**2 + (yy-y)**2 > (exclude_radius+4)**2
    peaks = (complete & outside & ((mask & 4) == 0) & (scores >= threshold)
             & (scores == maximum_filter(scores, size=7, mode="constant", cval=-np.inf)))
    py, px = np.nonzero(peaks)
    if not len(px):
        return np.empty((0, 2))
    positions = np.column_stack((px, py))
    # Exclude close detected neighbors, including equal-valued plateau peaks.
    nearest = cKDTree(positions).query(positions, k=2)[0][:, 1]
    selected = np.flatnonzero(nearest >= 8)
    selected = sorted(selected, key=lambda i: (-float(scores[py[i], px[i]]), int(py[i]), int(px[i])))
    counts, centers = {}, []
    gy, gx = np.mgrid[-3:4, -3:4]
    disk = gx*gx+gy*gy <= 9
    for i in selected:
        a, b = int(px[i]), int(py[i])
        tile = (a//tile_size, b//tile_size)
        if counts.get(tile, 0) >= per_tile:
            continue
        weights = np.where(disk, np.maximum(data[b-3:b+4, a-3:a+4], 0), 0).astype(np.float64)
        total = weights.sum()
        if total <= 0 or not np.isfinite(total):
            continue
        cx = a+float(np.sum(weights*gx)/total)
        cy = b+float(np.sum(weights*gy)/total)
        centers.append((cx, cy))
        counts[tile] = counts.get(tile, 0)+1
    return np.asarray(centers, dtype=np.float64).reshape(-1, 2)


def wcs_map(points, reference_wcs, moving_wcs):
    """Reference x,y -> nominal moving x,y, with full celestial distortions."""
    sky = pixel_to_skycoord(points[..., 0], points[..., 1], reference_wcs, origin=0, mode="all")
    x, y = skycoord_to_pixel(sky, moving_wcs, origin=0, mode="all")
    return np.stack((x, y), axis=-1)


def match_stars(reference, nominal, moving, radius=5.):
    """Mutual nearest neighbors, excluding ambiguous neighbors within radius."""
    finite = np.isfinite(nominal).all(axis=1)
    rid = np.flatnonzero(finite)
    if not len(rid) or not len(moving):
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    distances, neighbors = cKDTree(moving).query(nominal[rid], k=2)
    reverse_d, reverse_i = cKDTree(nominal[rid]).query(moving, k=2)
    good = distances[:, 0] <= radius
    good &= distances[:, 1] > radius
    local = np.flatnonzero(good)
    mid = neighbors[local, 0]
    unique = (reverse_i[mid, 0] == local) & (reverse_d[mid, 1] > radius)
    return rid[local[unique]], mid[unique]


def _affine(nominal, measured):
    center = nominal.mean(axis=0)
    scale = nominal.std(axis=0)
    if np.any(scale < 1e-6):
        raise ValueError("Degenerate star geometry")
    design = np.column_stack(((nominal-center)/scale, np.ones(len(nominal))))
    if np.linalg.cond(design) > 1e4:
        raise ValueError("Ill-conditioned star geometry")
    coeff, _, rank, _ = np.linalg.lstsq(design, measured, rcond=None)
    if rank != 3:
        raise ValueError("Degenerate affine fit")
    matrix = coeff[:2].T/scale
    offset = coeff[2]-matrix@center
    return matrix, offset


def apply_affine(points, matrix, offset):
    return points @ np.asarray(matrix).T + np.asarray(offset)


def _errors(nominal, measured, matrix, offset):
    return np.linalg.norm(apply_affine(nominal, matrix, offset)-measured, axis=1)


def _stats(values):
    return {"count": int(len(values)), "median_px": float(np.median(values)),
            "rms_px": float(np.sqrt(np.mean(values**2))),
            "p90_px": float(np.percentile(values, 90)), "max_px": float(np.max(values))}


def fit_registration(reference, nominal, measured, reference_shape, *, seed=42, max_p90=1.5):
    """Robust affine correction to WCS map; holdout pairs never enter fitting."""
    reference, nominal, measured = (np.asarray(a, dtype=np.float64) for a in (reference, nominal, measured))
    if (reference.ndim != 2 or reference.shape[1] != 2 or nominal.shape != reference.shape
            or measured.shape != reference.shape or not all(np.isfinite(a).all() for a in (reference, nominal, measured))):
        raise ValueError("Invalid matched star coordinates")
    n = len(reference)
    if n < 24:
        raise ValueError("At least 24 unambiguous star matches are required")
    order = np.random.default_rng(seed).permutation(n)
    holdout = order[:max(8, n//4)]
    train = order[len(holdout):]
    inliers = train.copy()
    for _ in range(6):
        if len(inliers) < 16:
            raise ValueError("Too few training inliers")
        matrix, offset = _affine(nominal[inliers], measured[inliers])
        errors = _errors(nominal[inliers], measured[inliers], matrix, offset)
        med = np.median(errors)
        mad = 1.4826*np.median(np.abs(errors-med))
        kept = inliers[errors <= max(.35, med+4*mad)]
        if np.array_equal(kept, inliers):
            break
        inliers = kept
    if len(inliers) < 16:
        raise ValueError("Too few training inliers")
    matrix, offset = _affine(nominal[inliers], measured[inliers])
    before = np.linalg.norm(nominal-measured, axis=1)
    after = _errors(nominal, measured, matrix, offset)
    try:
        hull = ConvexHull(reference[inliers])
    except QhullError as exc:
        raise ValueError("Training stars lack two-dimensional coverage") from exc
    dims = np.asarray(reference_shape[::-1], dtype=float)
    spans = np.ptp(reference[inliers], axis=0)/dims
    hold_spans = np.ptp(reference[holdout], axis=0)/dims
    singular = np.linalg.svd(matrix, compute_uv=False)
    initial, refined = _stats(before[holdout]), _stats(after[holdout])
    reasons = []
    if np.any(spans < .30) or np.any(hold_spans < .20):
        reasons.append("insufficient_spatial_distribution")
    if np.linalg.det(matrix) <= 0 or np.any(singular < .95) or np.any(singular > 1.05):
        reasons.append("implausible_affine_correction")
    if refined["p90_px"] > max_p90:
        reasons.append("holdout_p90_above_limit")
    if refined["p90_px"] > initial["p90_px"]+.15:
        reasons.append("holdout_worse_than_initial_wcs")
    roles = np.full(n, "training_rejected", dtype=object)
    roles[inliers] = "training_inlier"
    roles[holdout] = "holdout"
    pairs = [{"reference_x_px": float(r[0]), "reference_y_px": float(r[1]),
              "nominal_moving_x_px": float(q[0]), "nominal_moving_y_px": float(q[1]),
              "measured_moving_x_px": float(m[0]), "measured_moving_y_px": float(m[1]),
              "role": str(role), "before_px": float(b), "after_px": float(a)}
             for r,q,m,role,b,a in zip(reference, nominal, measured, roles, before, after)]
    return {"status": "rejected" if reasons else "accepted", "rejection_reasons": reasons,
            "matrix": matrix.tolist(), "offset_px": offset.tolist(),
            "training_inlier_count": int(len(inliers)), "training_rejected_count": int(len(train)-len(inliers)),
            "holdout_count": int(len(holdout)),
            "training_before": _stats(before[inliers]), "training_after": _stats(after[inliers]),
            "holdout_before": initial, "holdout_after": refined,
            "training_span_fraction_xy": spans.tolist(), "holdout_span_fraction_xy": hold_spans.tolist(),
            "correction_singular_values": singular.tolist(),
            "training_hull_vertices_xy": reference[inliers][hull.vertices].tolist(),
            "training_hull_area_fraction": float(hull.volume/np.prod(dims)),
            "pairs": pairs}


def _inside_hull(x, y, equations):
    inside = np.ones(x.shape, dtype=bool)
    for a,b,c in equations:
        inside &= a*x+b*y+c <= 1e-7
    return inside


def resample(reference, moving, ref_wcs, mov_wcs, fit, *, chunk_rows=128):
    """Inverse mapping on reference grid; strict four-neighbor bilinear support."""
    if fit["status"] != "accepted":
        raise ValueError("Cannot resample a rejected registration")
    rd, rr, rm = reference
    md, mr, mm = moving
    rv, mv = _valid(rd, rr, rm), _valid(md, mr, mm)
    h,w = rd.shape
    mh,mw = md.shape
    output = AlignedMaps(np.where(rv,rd,np.nan).astype(np.float32),
                         np.full((h,w),np.nan,np.float32),
                         np.where(rv,rr,np.nan).astype(np.float32),
                         np.full((h,w),np.nan,np.float32),
                         np.where(rv,0,REF_INVALID).astype(np.uint8))
    hull = ConvexHull(np.asarray(fit["training_hull_vertices_xy"]))
    for y0 in range(0,h,chunk_rows):
        y1 = min(h,y0+chunk_rows)
        yy,xx = np.mgrid[y0:y1,:w]
        inside = _inside_hull(xx,yy,hull.equations)
        points = np.stack((xx,yy),axis=-1).astype(float)
        mapped = apply_affine(wcs_map(points,ref_wcs,mov_wcs), fit["matrix"], fit["offset_px"])
        mx,my = mapped[...,0],mapped[...,1]
        geometric = np.isfinite(mx)&np.isfinite(my)&(mx>=0)&(my>=0)&(mx<mw-1)&(my<mh-1)
        sx,sy = np.where(geometric,mx,0.),np.where(geometric,my,0.)
        ix,iy = np.floor(sx).astype(int),np.floor(sy).astype(int)
        fx,fy = sx-ix,sy-iy
        neighbors = ((iy,ix,(1-fx)*(1-fy)),(iy,ix+1,fx*(1-fy)),
                     (iy+1,ix,(1-fx)*fy),(iy+1,ix+1,fx*fy))
        valid = geometric.copy()
        value, noise = np.zeros(xx.shape),np.zeros(xx.shape)
        for j,i,weight in neighbors:
            good = mv[j,i]
            valid &= good
            value += weight*np.where(good,md[j,i],0)
            noise += weight*np.where(good,mr[j,i],0)
        use = valid&inside
        output.moving[y0:y1] = np.where(use,value,np.nan)
        output.moving_rms[y0:y1] = np.where(use,noise,np.nan)
        output.mask[y0:y1] |= np.where(valid,0,MOV_INVALID).astype(np.uint8)
        output.mask[y0:y1] |= np.where(inside,0,OUTSIDE_HULL).astype(np.uint8)
    return output


def _load_report(path):
    raw = path.read_bytes()
    source = json.loads(raw)
    if (source["schema_version"] != 1 or source["algorithm"]["name"] != "photutils_background2d_two_pass"
            or source["mask_bits"] != MASK_SCHEMA or not source["prediction"]["in_frame"]):
        raise ValueError("Unsupported background report or prediction")
    if not source.get("products",{}).get("fits"):
        raise ValueError("Background FITS product required")
    return source, hashlib.sha256(raw).hexdigest()


def analyze_registration(reference: Path, moving: Path, *, reference_maps=None, moving_maps=None,
                         match_radius=5., star_threshold=12., exclude_radius=64., seed=42,
                         max_p90=1.5, render_maps=False):
    for value,name,low,high in ((match_radius,"match radius",1,16),(star_threshold,"star threshold",5,1000),
                                (exclude_radius,"exclusion radius",8,256),(max_p90,"holdout limit",.1,5)):
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"Invalid {name}")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an unsigned 32-bit integer")
    ref, rhash = _load_report(reference)
    mov, mhash = _load_report(moving)
    if ref["targetname"] != mov["targetname"] or ref["image"]["sha256"] == mov["image"]["sha256"]:
        raise ValueError("Require the same target in distinct original images")
    dt = float((Time(mov["prediction"]["epoch_utc"],format="isot",scale="utc")-
                Time(ref["prediction"]["epoch_utc"],format="isot",scale="utc")).sec)
    if not math.isfinite(dt) or abs(dt)<1:
        raise ValueError("Require distinct epochs")
    with ExitStack() as stack:
        def opened(source, override):
            p = source["products"]["fits"]
            return stack.enter_context(_maps(override or p["path"],p,source["image"],source["prediction"]))
        rh,rw,rmeta = opened(ref,reference_maps)
        mh,mw,mmeta = opened(mov,moving_maps)
        ra = tuple(rh[n].data for n in ("RESIDUAL","RMS","MASK"))
        ma = tuple(mh[n].data for n in ("RESIDUAL","RMS","MASK"))
        rp,mp = ref["prediction"],mov["prediction"]
        stars = extract_stars(*ra,x=rp["x_px"],y=rp["y_px"],exclude_radius=exclude_radius,threshold=star_threshold)
        other = extract_stars(*ma,x=mp["x_px"],y=mp["y_px"],exclude_radius=exclude_radius,threshold=star_threshold)
        nominal = wcs_map(stars,rw,mw) if len(stars) else np.empty((0,2))
        ri,mi = match_stars(stars,nominal,other,match_radius)
        fit = fit_registration(stars[ri],nominal[ri],other[mi],ra[0].shape,seed=seed,max_p90=max_p90)
        h,w = ra[0].shape
        moving_prediction = project_point(rw,mp,w,h)
        products = resample(ra,ma,rw,mw,fit) if render_maps and fit["status"]=="accepted" else None
        header = rw.to_header(relax=True)
        report = {"schema_version":1,"source_reference_background_sha256":rhash,
                  "source_moving_background_sha256":mhash,"reference_maps":rmeta,"moving_maps":mmeta,
                  "reference_image":ref["image"],"moving_image":mov["image"],"targetname":ref["targetname"],
                  "moving_minus_reference_epoch_s":dt,"reference_prediction_on_grid":rp,
                  "moving_prediction_on_grid":moving_prediction,"grid_shape":[h,w],
                  "algorithm":{"name":"wcs_plus_robust_affine_holdout","match_radius_moving_px":match_radius,
                               "star_threshold_pixel_rms":star_threshold,"target_exclusion_radius_px":exclude_radius,
                               "tile_size_px":256,"max_stars_per_tile":64,"seed":seed,"max_holdout_p90_px":max_p90,
                               "interpolation":"strict_bilinear_surface_brightness",
                               "astropy_version":version("astropy"),"numpy_version":version("numpy"),
                               "scipy_version":version("scipy")},
                  "reference_star_count":len(stars),"moving_star_count":len(other),"matched_star_count":len(ri),
                  "fit":fit,"mask_bits":{"reference_invalid":1,"moving_unsupported":2,"outside_training_hull":4},
                  "coverage":None,"flags":list(dict.fromkeys(ref["flags"]+mov["flags"]+[
                      "relative_registration_not_absolute_astrometry","holdout_pairs_selected_by_initial_wcs",
                      "registration_stars_not_catalogue_verified","centroids_not_psf_fits",
                      "bilinear_interpolation_correlates_noise","moving_rms_is_interpolated_pixel_scatter_not_uncertainty",
                      "not_flux_conserving_reprojection","no_photometric_or_psf_matching",
                      "instrument_coverage_unknown","prediction_not_detection"]))}
        if products is not None:
            mask = products.mask
            coverage = {"joint_valid_pixels":int(np.count_nonzero(mask==0)),
                        "joint_valid_fraction":float(np.mean(mask==0)),
                        "reference_invalid_pixels":int(np.count_nonzero(mask&REF_INVALID)),
                        "moving_unsupported_pixels":int(np.count_nonzero(mask&MOV_INVALID)),
                        "outside_training_hull_pixels":int(np.count_nonzero(mask&OUTSIDE_HULL))}
            for label,p in (("reference_prediction",rp),("moving_prediction",moving_prediction)):
                x,y = math.floor(p["x_px"]+.5),math.floor(p["y_px"]+.5)
                coverage[label+"_joint_valid"] = bool(0<=x<w and 0<=y<h and mask[y,x]==0)
            report["coverage"] = coverage
        return report,products,header


def write_aligned(path, products, header, report):
    primary = fits.PrimaryHDU()
    primary.header["REFSHA"] = report["reference_maps"]["sha256"]
    primary.header["MOVSHA"] = report["moving_maps"]["sha256"]
    hdus = [primary]
    for name,data in (("REF_RESID",products.reference),("MOV_RESID",products.moving),
                      ("REF_RMS",products.reference_rms),("MOV_RMS",products.moving_rms),("MASK",products.mask)):
        h = header.copy()
        if name=="MASK":
            h["MBIT1"]="Reference invalid"
            h["MBIT2"]="Moving interpolation unsupported"
            h["MBIT4"]="Outside training star hull"
        elif name=="MOV_RMS":
            h["COMMENT"]="Interpolated scatter proxy, not propagated uncertainty"
        hdus.append(fits.ImageHDU(data=data,header=h,name=name))
    path.parent.mkdir(parents=True,exist_ok=True)
    with open(path,"wb",opener=lambda name,flags: os.open(name,flags|os.O_EXCL,0o600)) as stream:
        fits.HDUList(hdus).writeto(stream,checksum=True)


def write_preview(path, products, report):
    # Same reference-grid crop and display scaling in both panels.
    h,w = products.mask.shape
    scale = min(1.,900/max(h,w))
    size = (max(1,round(w*scale)),max(1,round(h*scale)))
    image = Image.new("RGB",(2*size[0]+12,size[1]+24),(20,24,30))
    draw = ImageDraw.Draw(image)
    for i,(data,rms,label) in enumerate(((products.reference,products.reference_rms,"Reference"),
                                        (products.moving,products.moving_rms,"Registered moving"))):
        good = products.mask==0
        pixels = np.zeros((h,w),np.uint8)
        pixels[good] = np.rint(np.clip((data[good]/rms[good]+3)/11,0,1)*255).astype(np.uint8)
        panel = Image.fromarray(pixels).convert("RGB").resize(size,Image.Resampling.BOX)
        ox = i*(size[0]+12)
        image.paste(panel,(ox,24))
        draw.text((ox+4,4),label,fill="white")
        for key,color in (("reference_prediction_on_grid",(0,255,220)),("moving_prediction_on_grid",(255,190,60))):
            p=report[key]
            if p["in_frame"]:
                x=ox+(p["x_px"]+.5)*size[0]/w-.5
                y=24+(p["y_px"]+.5)*size[1]/h-.5
                draw.ellipse((x-5,y-5,x+5,y+5),outline=color)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as stream:
        image.save(stream,format="PNG")
