"""Two-epoch comet-centered stacking of matched nightly images."""
from contextlib import contextmanager
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from PIL import Image, ImageDraw

from comettrace.astrometry.projection import project_point
from comettrace.blink import MASK_BITS
from comettrace.difference import _stats
from comettrace.fitsio import sha256_file

EXTENSIONS = ("REF_MATCH", "MOV_MATCH", "DIFFERENCE", "MASK")
INPUT_MASK = {**MASK_BITS, "convolution_or_input_unsupported": 8}
MIN_CONTROLS = 100
APERTURES = (3, 5, 8, 16)


def shift_cutout(data, mask, x, y, radius):
    """Output integer offsets from fractional predicted position, strict bilinear."""
    if data.ndim != 2 or mask.shape != data.shape:
        raise ValueError("Invalid input map shape")
    if mask.dtype.kind != "u" or np.any(mask & ~np.array(15, dtype=mask.dtype)):
        raise ValueError("Unknown difference mask bits")
    h,w = data.shape
    if not (math.isfinite(x) and math.isfinite(y) and 0 <= x < w and 0 <= y < h):
        raise ValueError("Prediction outside input grid")
    yy,xx=np.mgrid[-radius:radius+1,-radius:radius+1]
    mx,my=xx+x,yy+y
    inside=(mx>=0)&(my>=0)&(mx<w-1)&(my<h-1)
    sx,sy=np.where(inside,mx,0.),np.where(inside,my,0.)
    ix,iy=np.floor(sx).astype(int),np.floor(sy).astype(int)
    fx,fy=sx-ix,sy-iy
    if min(h,w)<2:
        raise ValueError("Input grid too small for interpolation")
    valid=inside.copy()
    result=np.zeros(xx.shape,dtype=np.float64)
    for j,i,weight in ((iy,ix,(1-fx)*(1-fy)),(iy,ix+1,fx*(1-fy)),
                       (iy+1,ix,(1-fx)*fy),(iy+1,ix+1,fx*fy)):
        good=(mask[j,i]==0)&np.isfinite(data[j,i])
        valid &= good
        result += weight*np.where(good,data[j,i],0.)
    return np.where(valid,result,np.nan).astype(np.float32),valid


def paired_samples(reference,moving,valid,radius,control_radius):
    """Identical aperture geometry and control positions in both shifted images."""
    center=control_radius
    yy,xx=np.mgrid[-radius:radius+1,-radius:radius+1]
    sel=xx*xx+yy*yy<=radius**2
    dx,dy=xx[sel],yy[sel]
    def at(x,y):
        a,b=x+dx,y+dy
        if not valid[b,a].all():
            return None
        return (float(reference[b,a].sum(dtype=np.float64)),
                float(moving[b,a].sum(dtype=np.float64)))
    target=at(center,center)
    controls=[]
    spacing=2*radius+3
    # Extra margin separates native bilinear footprints as well as output disks.
    for y in range(radius+1,2*center-radius,spacing):
        for x in range(radius+1,2*center-radius,spacing):
            d=math.hypot(x-center,y-center)
            if not 64+radius+2 <= d <= center-radius-2:
                continue
            value=at(x,y)
            if value is not None:
                controls.append(value)
    return target,np.asarray(controls,dtype=np.float64).reshape(-1,2),int(len(dx))


def _calibration(values):
    cal=_stats(values)
    cal["status"]=("insufficient_controls" if cal["count"]<MIN_CONTROLS else
                   "degenerate_controls" if cal["mad_sigma"]<=0 else "ok")
    return cal


def choose_weights(controls,mode):
    if mode not in ("equal","empirical"):
        raise ValueError("Unknown stacking weight mode")
    a,b=(_calibration(controls[:,i]) for i in range(2))
    if mode=="equal":
        weights=np.array([.5,.5])
    else:
        if a["status"]!="ok" or b["status"]!="ok":
            raise ValueError("Insufficient calibrated paired controls for empirical weights")
        # Algebraically inverse squared scatter, normalized without overflow.
        sig=np.array([a["mad_sigma"],b["mad_sigma"]])
        weights=(sig.min()/sig)**2
        weights/=weights.sum()
    return weights,{"mode":mode,"reference":float(weights[0]),"moving":float(weights[1]),
                    "aperture_radius_px":5,"reference_calibration":a,"moving_calibration":b}


def _measure(value,controls):
    cal=_calibration(controls)
    score=None
    if value is not None and cal["status"]=="ok":
        score=float((value-cal["median"])/cal["mad_sigma"])
    return {"sum_residual":value,"calibration":cal,"empirical_score":score,
            "status":"incomplete_coverage" if value is None else cal["status"]}


def stack_nights(reference,moving,mask,predictions,*,radius=128,control_radius=384,weight_mode="equal"):
    if reference.shape!=moving.shape or mask.shape!=reference.shape:
        raise ValueError("Matched map shapes differ")
    if type(radius) is not int or not 16<=radius<=512:
        raise ValueError("Output radius must be an integer in [16, 512]")
    if type(control_radius) is not int or not max(radius,128)<=control_radius<=1024:
        raise ValueError("Control radius must be an integer between max(radius, 128) and 1024")
    if len(predictions)!=2 or not all(p["in_frame"] for p in predictions):
        raise ValueError("Both predictions must be inside the reference grid")
    arrays,coverage=zip(*(shift_cutout(data,mask,float(p["x_px"]),float(p["y_px"]),control_radius)
                          for data,p in zip((reference,moving),predictions)))
    ref,mov=arrays
    rv,mv=coverage
    valid=rv&mv
    if not valid.any():
        raise ValueError("No jointly supported comet-centered pixels")
    samples={r:paired_samples(ref,mov,valid,r,control_radius) for r in APERTURES}
    weights,weight_info=choose_weights(samples[5][1],weight_mode)
    rows=[]
    for r,(target,controls,count) in samples.items():
        combined=controls@weights
        values=[None,None,None] if target is None else [*target,float(np.asarray(target)@weights)]
        measured=[_measure(v,c) for v,c in zip(values,(controls[:,0],controls[:,1],combined))]
        # Compare actual paired aperture scatter, not a theoretical independent-pixel formula.
        gains={}
        for name,individual in zip(("reference","moving"),measured[:2]):
            a,b=individual["calibration"],measured[2]["calibration"]
            gains[name]=(a["mad_sigma"]/b["mad_sigma"] if
                         a["status"]==b["status"]=="ok" else None)
        rows.append({"radius_px":r,"pixel_count":count,"reference":measured[0],
                     "moving":measured[1],"stack":measured[2],
                     "aperture_scatter_ratio_to_stack":gains})
    crop=np.s_[control_radius-radius:control_radius+radius+1,
               control_radius-radius:control_radius+radius+1]
    ref,mov,rv,mv,valid=(a[crop] for a in (ref,mov,rv,mv,valid))
    output_mask=(np.where(rv,0,1)|np.where(mv,0,2)).astype(np.uint8)
    ref=np.where(valid,ref,np.nan).astype(np.float32)
    mov=np.where(valid,mov,np.nan).astype(np.float32)
    stack=(weights[0]*ref+weights[1]*mov).astype(np.float32)
    count=rv.astype(np.uint8)+mv.astype(np.uint8)
    report={"weights":weight_info,"forced_apertures":rows,
            "coverage":{"joint_valid_pixels":int(valid.sum()),"joint_valid_fraction":float(valid.mean()),
                        "reference_supported_pixels":int(rv.sum()),"moving_supported_pixels":int(mv.sum()),
                        "center_joint_valid":bool(valid[radius,radius])}}
    if not valid.any():
        raise ValueError("No jointly supported pixels in output crop")
    return report,{"REF_COMET":ref,"MOV_COMET":mov,"STACK":stack,"COUNT":count,"MASK":output_mask}


@contextmanager
def open_matched(difference:Path,*,matched_path=None):
    raw=difference.read_bytes()
    source=json.loads(raw)
    if (source["schema_version"]!=1 or source["algorithm"]["name"]!="global_gaussian_psf_relative_flux_difference"
            or source["fit"]["status"]!="accepted" or source["mask_bits"]!=INPUT_MASK):
        raise ValueError("Expected accepted difference report with supported mask schema")
    product=source.get("products",{}).get("fits")
    if not product:
        raise ValueError("Matched FITS product required; rerun difference with --products")
    path=Path(matched_path or product["path"])
    digest=sha256_file(path)
    if digest!=product["sha256"]:
        raise ValueError("Matched FITS SHA-256 mismatch")
    shape=tuple(source["grid_shape"])
    if len(shape)!=2 or any(type(n) is not int or n<=0 for n in shape):
        raise ValueError("Invalid reference grid shape")
    predictions=source["predictions"]
    if len(predictions)!=2:
        raise ValueError("Expected two nightly predictions")
    dt=float((Time(predictions[1]["epoch_utc"],format="isot",scale="utc")-
              Time(predictions[0]["epoch_utc"],format="isot",scale="utc")).sec)
    if not math.isfinite(dt) or abs(dt)<1:
        raise ValueError("Require distinct epochs")
    with fits.open(path,mode="readonly",memmap=True) as hdul:
        hdul.verify("exception")
        if tuple(h.name for h in hdul)!=("PRIMARY",*EXTENSIONS):
            raise ValueError("Unexpected matched FITS layout")
        if hdul[0].header.get("ALIGNSHA")!=source["aligned_maps"]["sha256"]:
            raise ValueError("Matched FITS source identity mismatch")
        if not math.isclose(float(hdul[0].header["MOVSCALE"]),float(source["fit"]["moving_to_reference_scale"]),
                            rel_tol=1e-12):
            raise ValueError("Matched FITS flux scale mismatch")
        for h in hdul:
            if h.verify_checksum()!=1 or h.verify_datasum()!=1:
                raise ValueError("Invalid or missing FITS checksum")
        wcs=WCS(hdul["REF_MATCH"].header,naxis=2)
        header=wcs.to_header(relax=True)
        for name in EXTENSIONS:
            if hdul[name].shape!=shape:
                raise ValueError("Matched map dimensions mismatch")
            if WCS(hdul[name].header,naxis=2).to_header(relax=True)!=header:
                raise ValueError("Matched maps have different celestial WCS")
        for p in predictions:
            actual=project_point(wcs,p,shape[1],shape[0])
            if not actual["in_frame"] or math.hypot(actual["x_px"]-p["x_px"],actual["y_px"]-p["y_px"])>.001:
                raise ValueError("Prediction does not match matched-map WCS")
        yield source, hashlib.sha256(raw).hexdigest(), {"path":str(path),"sha256":digest}, predictions, dt, hdul


def analyze_cometstack(difference:Path,*,matched_path=None,radius=128,control_radius=384,weight_mode="equal"):
    with open_matched(difference,matched_path=matched_path) as (source,source_hash,meta,predictions,dt,hdul):
        result,maps=stack_nights(hdul["REF_MATCH"].data,hdul["MOV_MATCH"].data,hdul["MASK"].data,
                                 predictions,radius=radius,control_radius=control_radius,weight_mode=weight_mode)
    report={"schema_version":1,"source_difference_sha256":source_hash,
            "matched_maps":meta,"targetname":source["targetname"],
            "predictions":predictions,"moving_minus_reference_epoch_s":dt,
            "reference_grid_displacement_px":[predictions[1][k]-predictions[0][k] for k in ("x_px","y_px")],
            "relative_flux_scale":source["fit"]["moving_to_reference_scale"],
            "coordinate_system":"comet_centered_reference_grid_pixel_offsets_not_celestial_wcs",
            "output_shape":[2*radius+1,2*radius+1],"center_xy_px":[radius,radius],
            "mask_bits":{"reference_unsupported":1,"moving_unsupported":2},
            "algorithm":{"name":"two_epoch_comet_centered_matched_mean","radius_px":radius,
                         "control_radius_px":control_radius,"min_controls":MIN_CONTROLS,
                         "interpolation":"strict_bilinear_surface_brightness",
                         "numpy_version":version("numpy"),"astropy_version":version("astropy")},
            **result,"flags":list(dict.fromkeys(source["flags"]+[
                "stack_center_is_prediction_not_measured_position",
                "comet_translation_on_reference_pixel_grid_approximation",
                "two_nightly_stacks_not_individual_exposures",
                "no_stationary_star_rejection","two_epochs_cannot_robustly_reject_outliers",
                "empirical_weights_not_propagated_inverse_variance",
                "control_apertures_include_shifted_stars",
                "weights_and_scores_share_control_sample",
                "aperture_scatter_ratio_not_calibrated_snr_gain",
                "brightness_may_vary_between_epochs","no_celestial_wcs_for_combined_frame",
                "no_comet_identifications"]))}
    return report,maps


def write_products(path,maps,report):
    primary=fits.PrimaryHDU()
    primary.header["MATCHSHA"]=report["matched_maps"]["sha256"]
    primary.header["REFWGT"]=report["weights"]["reference"]
    primary.header["MOVWGT"]=report["weights"]["moving"]
    primary.header["COMMENT"]="Comet-centered pixel offsets; no single celestial WCS"
    hdus=[primary]
    for name,data in maps.items():
        h=fits.Header()
        h["CTYPE1"]="LINEAR"
        h["CTYPE2"]="LINEAR"
        h["CRPIX1"]=report["center_xy_px"][0]+1
        h["CRPIX2"]=report["center_xy_px"][1]+1
        h["CRVAL1"]=0.
        h["CRVAL2"]=0.
        h["CDELT1"]=1.
        h["CDELT2"]=1.
        h["COMMENT"]="Reference-grid pixel offsets from predicted comet position"
        if name=="MASK":
            h["MBIT1"]="Reference unsupported"
            h["MBIT2"]="Moving unsupported"
        hdus.append(fits.ImageHDU(data=data,header=h,name=name))
    path.parent.mkdir(parents=True,exist_ok=True)
    with open(path,"wb",opener=lambda name,flags:os.open(name,flags|os.O_EXCL,0o600)) as stream:
        fits.HDUList(hdus).writeto(stream,checksum=True)


def write_preview(path,maps,report):
    good=maps["MASK"]==0
    ref,mov,stack=(maps[k] for k in ("REF_COMET","MOV_COMET","STACK"))
    scatter=_stats(stack[good])
    scale=max(scatter["mad_sigma"],1e-6)
    low,high=-3*scale,8*scale
    h,w=stack.shape
    panel=max(w,128)
    image=Image.new("RGB",(3*panel+16,h+24),(18,22,27))
    draw=ImageDraw.Draw(image)
    for i,(data,label) in enumerate(zip((ref,mov,stack),("Reference","Moving","Comet stack"))):
        values=np.zeros((h,w,3),np.uint8)
        values[~good]=(45,28,48)
        values[good]=np.rint(np.clip((data[good]-low)/(high-low),0,1)*255).astype(np.uint8)[:,None]
        ox=i*(panel+8)
        image.paste(Image.fromarray(values),(ox,24))
        draw.text((ox+4,4),label,fill="white")
        x,y=report["center_xy_px"]
        draw.ellipse((ox+x-8,y+24-8,ox+x+8,y+24+8),outline=(0,255,220))
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as stream:
        image.save(stream,format="PNG")
    return {"display_limits":[low,high],"shared_intensity_stretch":True}
