"""Experimental relative photometric and Gaussian PSF matching."""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree

from comettrace.astrometry.projection import project_point
from comettrace.blink import MASK_BITS, EXTENSIONS, crop_bounds
from comettrace.fitsio import sha256_file

MIN_TRAIN = 16
MIN_HOLDOUT = 8
MIN_CONTROLS = 100
SUPPORT_INVALID = 8


@dataclass(slots=True)
class DifferenceMaps:
    reference: np.ndarray
    moving: np.ndarray
    difference: np.ndarray
    mask: np.ndarray


@contextmanager
def open_aligned(registration, aligned_path=None):
    raw = Path(registration).read_bytes()
    source = json.loads(raw)
    if (source["schema_version"] != 1
            or source["algorithm"]["name"] != "wcs_plus_robust_affine_holdout"
            or source["fit"]["status"] != "accepted" or source["mask_bits"] != MASK_BITS):
        raise ValueError("Expected accepted registration with supported mask schema")
    product = source.get("products", {}).get("fits")
    if not product:
        raise ValueError("Aligned FITS product required")
    path = Path(aligned_path or product["path"])
    digest = sha256_file(path)
    if digest != product["sha256"]:
        raise ValueError("Aligned FITS SHA-256 mismatch")
    shape = tuple(source["grid_shape"])
    if len(shape) != 2 or any(type(n) is not int or n <= 0 for n in shape):
        raise ValueError("Invalid reference grid shape")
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
        wcs = WCS(hdul["REF_RESID"].header, naxis=2)
        header = wcs.to_header(relax=True)
        for name in EXTENSIONS:
            if hdul[name].shape != shape:
                raise ValueError("Aligned grid dimensions mismatch")
            if WCS(hdul[name].header, naxis=2).to_header(relax=True) != header:
                raise ValueError("Aligned extensions have different celestial WCS")
        for key in ("reference_prediction_on_grid", "moving_prediction_on_grid"):
            p = source[key]
            actual = project_point(wcs, p, shape[1], shape[0])
            if math.hypot(actual["x_px"]-p["x_px"], actual["y_px"]-p["y_px"]) > .001:
                raise ValueError("Prediction does not match aligned WCS")
        yield source, hashlib.sha256(raw).hexdigest(), {"path": str(path), "sha256": digest}, hdul, header


def _stats(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"count": 0, "median": None, "mad_sigma": None}
    med = float(np.median(values))
    return {"count": int(len(values)), "median": med,
            "mad_sigma": float(1.4826*np.median(np.abs(values-med)))}


def _stamp(data, valid, x, y):
    """Fixed aperture, local median sky and descriptive circular moment width."""
    ix, iy = math.floor(x+.5), math.floor(y+.5)
    radius = 14
    if not (radius <= ix < data.shape[1]-radius and radius <= iy < data.shape[0]-radius):
        return None
    area = np.s_[iy-radius:iy+radius+1, ix-radius:ix+radius+1]
    yy, xx = np.mgrid[iy-radius:iy+radius+1, ix-radius:ix+radius+1]
    d2 = (xx-x)**2+(yy-y)**2
    aperture, annulus, core = d2 <= 8**2, (d2 >= 10**2)&(d2 <= 13**2), d2 <= 6**2
    if not np.all(valid[area][aperture|annulus]):
        return None
    cut = data[area].astype(np.float64)
    sky = float(np.median(cut[annulus]))
    signal = cut-sky
    flux = float(signal[aperture].sum())
    if flux <= 0:
        return None
    weight = np.maximum(signal[core], 0)
    total = float(weight.sum())
    if total <= 0:
        return None
    cx, cy = float(np.sum(weight*xx[core])/total), float(np.sum(weight*yy[core])/total)
    u, v = xx[core]-cx, yy[core]-cy
    cov = np.array([[np.sum(weight*u*u), np.sum(weight*u*v)],
                    [np.sum(weight*u*v), np.sum(weight*v*v)]])/total
    eig = np.maximum(np.linalg.eigvalsh(cov), 0)
    sigma = float(np.sqrt(eig.mean()))
    ratio = float(np.sqrt(eig[0]/eig[1])) if eig[1] > 0 else 0.
    return {"flux": flux, "sigma_px": sigma, "axis_ratio": ratio,
            "centroid_offset_px": math.hypot(cx-x, cy-y),
            "peak": float(signal[aperture].max()), "pixels": signal[aperture]}


def select_stars(reference, moving, ref_rms, mov_rms, valid, pairs, predictions):
    coords = np.array([[p["reference_x_px"], p["reference_y_px"]] for p in pairs], dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 2 or not np.isfinite(coords).all():
        raise ValueError("Invalid registration star pairs")
    nearest = cKDTree(coords).query(coords, k=2)[0][:,1]
    selected = []
    rejected = {}
    def reject(reason):
        rejected[reason] = rejected.get(reason, 0)+1
    for i, (x,y) in enumerate(coords):
        role = pairs[i]["role"]
        if role not in ("training_inlier", "holdout"):
            reject("not_registration_inlier_or_holdout")
            continue
        if nearest[i] < 28:
            reject("nearby_registration_star")
            continue
        if any(math.hypot(x-p["x_px"],y-p["y_px"]) < 80 for p in predictions):
            reject("near_target_prediction")
            continue
        a,b = _stamp(reference,valid,x,y),_stamp(moving,valid,x,y)
        if a is None or b is None:
            reject("invalid_or_nonpositive_aperture")
            continue
        ix,iy=math.floor(x+.5),math.floor(y+.5)
        if (a["peak"] < 15*ref_rms[iy,ix] or b["peak"] < 15*mov_rms[iy,ix]
                or any(not .6 <= z["sigma_px"] <= 3.5 or z["axis_ratio"] < .65
                       or z["centroid_offset_px"] > 2. for z in (a,b))):
            reject("weak_or_noncompact_star")
            continue
        selected.append({"pair_index":i,"role":role,"x_px":float(x),"y_px":float(y),
                         "reference":{k:v for k,v in a.items() if k!="pixels"},
                         "moving":{k:v for k,v in b.items() if k!="pixels"}})
    return selected, rejected


def _smooth(data, valid, sigma):
    radius = math.ceil(4*sigma)
    supported = maximum_filter((~valid).astype(np.uint8),size=2*radius+1,
                               mode="constant",cval=1)==0
    values = gaussian_filter(np.where(valid,data,0).astype(np.float32),
                             sigma,radius=radius,mode="constant",cval=0)
    return values, supported


def _training_scale(stars, reference, moving, valid):
    ratios = []
    for row in stars:
        if row["role"]!="training_inlier":
            continue
        a,b=_stamp(reference,valid,row["x_px"],row["y_px"]),_stamp(moving,valid,row["x_px"],row["y_px"])
        if a is not None and b is not None:
            ratios.append(math.log(a["flux"]/b["flux"]))
    if len(ratios)<MIN_TRAIN:
        raise ValueError("Insufficient valid photometric training stars")
    values=np.asarray(ratios)
    med=np.median(values)
    mad=1.4826*np.median(np.abs(values-med))
    kept=values[np.abs(values-med)<=max(.15,4*mad)]
    if len(kept)<MIN_TRAIN:
        raise ValueError("Insufficient photometric training inliers")
    scale=float(np.exp(np.median(kept)))
    if not .01 <= scale <= 100:
        raise ValueError("Implausible relative flux scale")
    return scale, {"available_count":len(values),"inlier_count":len(kept),
                   "log_ratio_mad_sigma":float(mad)}


def _holdout(stars, reference, moving, valid, matched_ref, matched_mov, matched_valid, scale, raw_scale):
    rows=[]
    for row in stars:
        if row["role"]!="holdout":
            continue
        x,y=row["x_px"],row["y_px"]
        a,b=_stamp(reference,valid,x,y),_stamp(moving,valid,x,y)
        c,d=_stamp(matched_ref,matched_valid,x,y),_stamp(matched_mov,matched_valid,x,y)
        if any(z is None for z in (a,b,c,d)):
            continue
        def error(ref,mov,s):
            return float(np.abs(s*mov["pixels"]-ref["pixels"]).sum()/ref["flux"])
        rows.append({"pair_index":row["pair_index"],
                     "unscaled_l1":error(a,b,1.),
                     "scaled_only_l1":error(a,b,raw_scale),
                     "matched_l1":error(c,d,scale),
                     "scaled_only_flux_error_fraction":abs(raw_scale*b["flux"]/a["flux"]-1),
                     "matched_flux_error_fraction":abs(scale*d["flux"]/c["flux"]-1)})
    if len(rows)<MIN_HOLDOUT:
        raise ValueError("Insufficient usable held-out photometric stars")
    return {"count":len(rows),"rows":rows,
            **{k:_stats([r[k] for r in rows]) for k in (
                "unscaled_l1","scaled_only_l1","matched_l1",
                "scaled_only_flux_error_fraction","matched_flux_error_fraction")}}


def fit_difference(reference,moving,ref_rms,mov_rms,mask,pairs,predictions):
    if reference.ndim!=2 or any(a.shape!=reference.shape for a in (moving,ref_rms,mov_rms,mask)):
        raise ValueError("Aligned map shapes differ")
    if mask.dtype.kind!="u" or np.any(mask & ~np.array(7,dtype=mask.dtype)):
        raise ValueError("Unknown registration mask bits")
    valid=((mask==0)&np.isfinite(reference)&np.isfinite(moving)&np.isfinite(ref_rms)
           &np.isfinite(mov_rms)&(ref_rms>0)&(mov_rms>0))
    stars,rejected=select_stars(reference,moving,ref_rms,mov_rms,valid,pairs,predictions)
    train=[r for r in stars if r["role"]=="training_inlier"]
    hold=[r for r in stars if r["role"]=="holdout"]
    if len(train)<MIN_TRAIN or len(hold)<MIN_HOLDOUT:
        raise ValueError(f"Insufficient selected stars: training={len(train)}, holdout={len(hold)}")
    a=float(np.median([r["reference"]["sigma_px"] for r in train]))
    b=float(np.median([r["moving"]["sigma_px"] for r in train]))
    target=math.sqrt(max(a*a,b*b)+.6**2)
    ka,kb=math.sqrt(target*target-a*a),math.sqrt(target*target-b*b)
    raw_scale,raw_stats=_training_scale(stars,reference,moving,valid)
    ra,va=_smooth(reference,valid,ka)
    mb,vb=_smooth(moving,valid,kb)
    use=valid&va&vb
    scale,scale_stats=_training_scale(stars,ra,mb,use)
    validation=_holdout(stars,reference,moving,valid,ra,mb,use,scale,raw_scale)
    before=validation["scaled_only_l1"]["median"]
    after=validation["matched_l1"]["median"]
    reasons=[]
    if after>before*1.10+.02:
        reasons.append("matched_holdout_l1_worse_than_scaled_only")
    if after>.5:
        reasons.append("large_heldout_stellar_residual")
    if validation["matched_flux_error_fraction"]["median"]>.25:
        reasons.append("large_heldout_flux_mismatch")
    output_mask=mask.astype(np.uint8,copy=True)
    output_mask[~use]|=SUPPORT_INVALID
    ra[~use]=np.nan
    mb*=scale
    mb[~use]=np.nan
    delta=mb-ra
    products=DifferenceMaps(ra,mb,delta,output_mask)
    fit={"status":"rejected" if reasons else "accepted","rejection_reasons":reasons,
         "training_star_count":len(train),"holdout_selected_count":len(hold),
         "selection_rejections":rejected,"selected_stars":stars,
         "reference_moment_sigma_px":a,"moving_moment_sigma_px":b,
         "nominal_common_sigma_px":target,"reference_kernel_sigma_px":ka,"moving_kernel_sigma_px":kb,
         "raw_moving_to_reference_scale":raw_scale,"moving_to_reference_scale":scale,
         "raw_scale_training":raw_stats,"matched_scale_training":scale_stats,
         "holdout":validation}
    return fit,products


def forced_apertures(delta,mask,predictions,control_radius=384):
    """Signed aperture sums; translated disjoint controls with the same pixel phase."""
    h,w=delta.shape
    valid=(mask==0)&np.isfinite(delta)
    output=[]
    for index,p in enumerate(predictions):
        x,y=float(p["x_px"]),float(p["y_px"])
        ix,iy=math.floor(x+.5),math.floor(y+.5)
        sign=-1 if index==0 else 1
        measures=[]
        for radius in (3,5,8,16):
            yy,xx=np.mgrid[-radius-1:radius+2,-radius-1:radius+2]
            sel=(xx-(x-ix))**2+(yy-(y-iy))**2<=radius**2
            dx,dy=xx[sel],yy[sel]
            def sample(cx,cy):
                a,b=cx+dx,cy+dy
                if (a.min()<0 or b.min()<0 or a.max()>=w or b.max()>=h or not valid[b,a].all()):
                    return None
                return float(delta[b,a].sum(dtype=np.float64))
            flux=sample(ix,iy)
            spacing=2*radius+3
            controls=[]
            for cy in range(max(0,iy-control_radius),min(h,iy+control_radius+1),spacing):
                for cx in range(max(0,ix-control_radius),min(w,ix+control_radius+1),spacing):
                    if math.hypot(cx-ix,cy-iy)>control_radius-radius-2:
                        continue
                    if any(math.hypot(cx-q["x_px"],cy-q["y_px"])<64+radius+2 for q in predictions):
                        continue
                    value=sample(cx,cy)
                    if value is not None:
                        controls.append(value)
            cal=_stats(controls)
            score=None
            if flux is not None and cal["count"]>=MIN_CONTROLS and cal["mad_sigma"]>0:
                score=(flux-cal["median"])/cal["mad_sigma"]
            status=("incomplete_coverage" if flux is None else "ok" if score is not None
                    else "insufficient_controls" if cal["count"]<MIN_CONTROLS else "degenerate_controls")
            measures.append({"radius_px":radius,"pixel_count":int(len(dx)),"sum_difference":flux,
                             "calibration":cal,"status":status,"empirical_score":score,
                             "expected_sign_score":sign*score if score is not None else None})
        output.append({"epoch":"reference" if index==0 else "moving","expected_sign":sign,
                       "prediction":p,"apertures":measures})
    return output


def analyze_difference(registration:Path,*,aligned_path=None,control_radius=384):
    if type(control_radius) is not int or not 128<=control_radius<=1024:
        raise ValueError("Control radius must be an integer in [128, 1024]")
    with open_aligned(registration,aligned_path) as (source,digest,meta,hdul,header):
        predictions=[source["reference_prediction_on_grid"],source["moving_prediction_on_grid"]]
        arrays=[hdul[n].data for n in EXTENSIONS]
        fit,products=fit_difference(*arrays,source["fit"]["pairs"],predictions)
        good=products.mask==0
        if not good.any():
            raise ValueError("No jointly supported difference pixels")
        report={"schema_version":1,"source_registration_sha256":digest,"aligned_maps":meta,
                "targetname":source["targetname"],"grid_shape":source["grid_shape"],
                "predictions":predictions,"difference_convention":"scaled_matched_moving_minus_matched_reference",
                "algorithm":{"name":"global_gaussian_psf_relative_flux_difference",
                             "control_radius_px":control_radius,"min_controls":MIN_CONTROLS,
                             "star_aperture_radius_px":8,"sky_annulus_px":[10,13],
                             "min_training_stars":MIN_TRAIN,"min_holdout_stars":MIN_HOLDOUT,
                             "numpy_version":version("numpy"),"scipy_version":version("scipy"),
                             "astropy_version":version("astropy")},
                "fit":fit,"mask_bits":{**MASK_BITS,"convolution_or_input_unsupported":8},
                "coverage":{"joint_valid_pixels":int(good.sum()),"joint_valid_fraction":float(good.mean())},
                "global_difference":_stats(products.difference[good]),
                "forced_measurements":forced_apertures(products.difference,products.mask,predictions,control_radius)
                                      if fit["status"]=="accepted" else None,
                "flags":list(dict.fromkeys(source["flags"]+[
                    "global_circular_gaussian_psf_approximation","relative_flux_scale_not_magnitude_calibration",
                    "holdout_selected_using_raw_compact_star_criteria","no_spatial_psf_or_transparency_model",
                    "difference_noise_correlated","control_apertures_may_include_stellar_residuals",
                    "empirical_scores_not_gaussian_significances","no_calibrated_detection_limit",
                    "forced_apertures_not_source_detection","no_comet_identifications"]))}
        return report,products if fit["status"]=="accepted" else None,header


def write_products(path,products,header,report):
    primary=fits.PrimaryHDU()
    primary.header["ALIGNSHA"]=report["aligned_maps"]["sha256"]
    primary.header["MOVSCALE"]=report["fit"]["moving_to_reference_scale"]
    hdus=[primary]
    for name,data in (("REF_MATCH",products.reference),("MOV_MATCH",products.moving),
                      ("DIFFERENCE",products.difference),("MASK",products.mask)):
        h=header.copy()
        if name=="MASK":
            h["MBIT1"]="Reference invalid"
            h["MBIT2"]="Moving interpolation unsupported"
            h["MBIT4"]="Outside registration training hull"
            h["MBIT8"]="Convolution or input unsupported"
        elif name=="DIFFERENCE":
            h["COMMENT"]="Scaled matched moving minus matched reference"
        hdus.append(fits.ImageHDU(data=data,header=h,name=name))
    path.parent.mkdir(parents=True,exist_ok=True)
    with open(path,"wb",opener=lambda name,flags:os.open(name,flags|os.O_EXCL,0o600)) as stream:
        fits.HDUList(hdus).writeto(stream,checksum=True)


def write_preview(path,products,report):
    x0,y0,x1,y1=crop_bounds(products.mask.shape,report["predictions"],margin=128)
    data=products.difference[y0:y1,x0:x1]
    good=(products.mask[y0:y1,x0:x1]==0)&np.isfinite(data)
    if not good.any():
        raise ValueError("No valid pixels in prediction preview")
    stats=_stats(data[good])
    scale=max(stats["mad_sigma"],1e-6)*5
    pixels=np.empty((*data.shape,3),np.uint8)
    pixels[~good]=(45,28,48)
    pixels[good]=np.rint(np.clip(data[good]/(2*scale)+.5,0,1)*255).astype(np.uint8)[:,None]
    im=Image.new("RGB",(max(data.shape[1],320),data.shape[0]+22),(18,22,27))
    im.paste(Image.fromarray(pixels),(0,22))
    draw=ImageDraw.Draw(im)
    draw.text((4,4),"MOV - REF | dark negative, bright positive",fill="white")
    for p,color in zip(report["predictions"],((0,255,220),(255,190,60))):
        x,y=p["x_px"]-x0,p["y_px"]-y0+22
        draw.ellipse((x-8,y-8,x+8,y+8),outline=color)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as stream:
        im.save(stream,format="PNG")
    return {"crop":{"x0":x0,"y0":y0,"x1_exclusive":x1,"y1_exclusive":y1},
            "symmetric_limits":[-scale,scale],"zero_display_gray":128}
