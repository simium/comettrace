"""Combine opposite-sign comet signatures from a single difference image."""
from importlib.metadata import version
import math
import os
from pathlib import Path

import numpy as np
from astropy.io import fits
from PIL import Image, ImageDraw

from comettrace.cometstack import (APERTURES, MIN_CONTROLS, _measure,
                                 open_matched, paired_samples, shift_cutout)
from comettrace.difference import _stats

EXCLUSION_RADIUS = 64
INTERPOLATION_MARGIN = 2
CONVENTION = "scaled_matched_moving_minus_matched_reference"


def _correlation(controls):
    if len(controls) < MIN_CONTROLS:
        return None
    if np.any(np.std(controls, axis=0) <= 0):
        return None
    value = float(np.corrcoef(controls.T)[0, 1])
    return value if math.isfinite(value) else None


def stack_signed(delta, mask, predictions, *, radius=128, control_radius=384):
    """Align -D at the reference prediction and +D at the moving prediction."""
    if type(radius) is not int or not 16 <= radius <= 512:
        raise ValueError("Output radius must be an integer in [16, 512]")
    if type(control_radius) is not int or not max(radius, 128) <= control_radius <= 1024:
        raise ValueError("Control radius must be an integer between max(radius, 128) and 1024")
    if len(predictions) != 2 or not all(p["in_frame"] for p in predictions):
        raise ValueError("Both predictions must be inside the reference grid")
    x0, y0 = (float(predictions[0][k]) for k in ("x_px", "y_px"))
    x1, y1 = (float(predictions[1][k]) for k in ("x_px", "y_px"))
    dx, dy = x1-x0, y1-y0
    separation = math.hypot(dx, dy)
    guard = EXCLUSION_RADIUS+INTERPOLATION_MARGIN
    if not math.isfinite(separation) or separation <= 2*guard:
        raise ValueError("Predictions too close for separated signed signatures")
    a, av = shift_cutout(delta, mask, x0, y0, control_radius)
    b, bv = shift_cutout(delta, mask, x1, y1, control_radius)
    a = -a
    yy, xx = np.ogrid[-control_radius:control_radius+1, -control_radius:control_radius+1]
    # At offset +displacement the reference cutout samples the moving
    # prediction; at -displacement the moving cutout samples the reference.
    opposite = (np.hypot(xx-dx, yy-dy) <= guard) | (np.hypot(xx+dx, yy+dy) <= guard)
    valid = av & bv & ~opposite
    if not valid.any():
        raise ValueError("No jointly supported signed pixels")
    rows = []
    for r in APERTURES:
        target, controls, count = paired_samples(a, b, valid, r, control_radius)
        combined = controls.mean(axis=1)
        values = (None, None, None) if target is None else (*target, (target[0]+target[1])/2)
        ref, mov, stack = [_measure(v, c) for v,c in zip(values,(controls[:,0],controls[:,1],combined))]
        # Descriptive ratios, not independent-noise or detection-significance estimates.
        ratios = {}
        for label, individual in (("reference",ref),("moving",mov)):
            u, v = individual["calibration"], stack["calibration"]
            ratios[label] = u["mad_sigma"]/v["mad_sigma"] if u["status"]==v["status"]=="ok" else None
        rows.append({"radius_px":r,"pixel_count":count,"reference_signed":ref,
                     "moving_signed":mov,"stack":stack,
                     "paired_control_count":len(controls),
                     "paired_control_pearson_r":_correlation(controls),
                     "aperture_scatter_ratio_to_stack":ratios})
    crop = np.s_[control_radius-radius:control_radius+radius+1,
                 control_radius-radius:control_radius+radius+1]
    a,b,av,bv,opposite,valid = (v[crop] for v in (a,b,av,bv,opposite,valid))
    if not valid.any():
        raise ValueError("No jointly supported pixels in output crop")
    outmask = (np.where(av,0,1)|np.where(bv,0,2)|np.where(opposite,4,0)).astype(np.uint8)
    a,b = (np.where(valid,v,np.nan).astype(np.float32) for v in (a,b))
    # Add in float64 to avoid overflow in the intermediate sum.
    combined = ((a.astype(np.float64)+b.astype(np.float64))*.5).astype(np.float32)
    count = av.astype(np.uint8)+bv.astype(np.uint8)
    return {
        "displacement_px":[dx,dy],"separation_px":separation,
        "weights":{"reference":.5,"moving":.5,"mode":"fixed_equal"},
        "forced_apertures":rows,
        "coverage":{"joint_valid_pixels":int(valid.sum()),"joint_valid_fraction":float(valid.mean()),
                    "reference_supported_pixels":int(av.sum()),"moving_supported_pixels":int(bv.sum()),
                    "opposite_prediction_excluded_pixels":int(opposite.sum()),
                    "center_joint_valid":bool(valid[radius,radius])}
    }, {"REF_SIGNED":a,"MOV_SIGNED":b,"STACK":combined,"COUNT":count,"MASK":outmask}


def analyze_signedstack(difference:Path, *, matched_path=None, radius=128, control_radius=384):
    with open_matched(difference,matched_path=matched_path) as (source,digest,meta,predictions,dt,hdul):
        if source.get("difference_convention") != CONVENTION:
            raise ValueError("Unsupported or missing signed difference convention")
        result,maps = stack_signed(hdul["DIFFERENCE"].data,hdul["MASK"].data,predictions,
                                   radius=radius,control_radius=control_radius)
    return {"schema_version":1,"source_difference_sha256":digest,"matched_maps":meta,
            "targetname":source["targetname"],"predictions":predictions,
            "moving_minus_reference_epoch_s":dt,"input_difference_convention":CONVENTION,
            "combination_convention":"mean_of_negative_reference_and_positive_moving_cutouts",
            "coordinate_system":"comet_centered_reference_grid_pixel_offsets_not_celestial_wcs",
            "output_shape":[2*radius+1,2*radius+1],"center_xy_px":[radius,radius],
            "mask_bits":{"reference_unsupported":1,"moving_unsupported":2,"opposite_prediction_exclusion":4},
            "algorithm":{"name":"two_epoch_signed_difference_mean","radius_px":radius,
                         "control_radius_px":control_radius,"min_controls":MIN_CONTROLS,
                         "prediction_exclusion_radius_px":EXCLUSION_RADIUS,
                         "interpolation_margin_px":INTERPOLATION_MARGIN,
                         "interpolation":"strict_bilinear_surface_brightness",
                         "numpy_version":version("numpy"),"astropy_version":version("astropy")},
            **result,"flags":list(dict.fromkeys(source["flags"]+[
                "signed_cutouts_share_one_difference_image",
                "paired_controls_may_overlap_across_pairs",
                "correlation_is_descriptive_not_covariance_model",
                "empirical_scores_not_gaussian_significances",
                "opposite_prediction_guard_not_extended_coma_model",
                "fixed_equal_weights_not_optimized_for_target",
                "subtraction_residuals_may_mimic_sources",
                "brightness_may_vary_between_epochs",
                "stack_center_is_prediction_not_measured_position",
                "no_celestial_wcs_for_combined_frame",
                "no_calibrated_detection_limit","no_comet_identifications"]))},maps


def write_products(path,maps,report):
    primary=fits.PrimaryHDU()
    primary.header["MATCHSHA"]=report["matched_maps"]["sha256"]
    primary.header["REFSIGN"]=-1
    primary.header["MOVSIGN"]=1
    primary.header["COMMENT"]="Mean of sign-corrected cutouts from one difference image"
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
            h["MBIT4"]="Opposite prediction exclusion"
        if name=="COUNT":
            h["COMMENT"]="Native cutout support count before opposite-sign exclusion"
        hdus.append(fits.ImageHDU(data=data,header=h,name=name))
    path.parent.mkdir(parents=True,exist_ok=True)
    with open(path,"wb",opener=lambda name,flags:os.open(name,flags|os.O_EXCL,0o600)) as stream:
        fits.HDUList(hdus).writeto(stream,checksum=True)


def write_preview(path,maps,report):
    good=maps["MASK"]==0
    frames=[maps[k] for k in ("REF_SIGNED","MOV_SIGNED","STACK")]
    scale=5*max(_stats(frames[2][good])["mad_sigma"],1e-6)
    h,w=good.shape
    panel=max(w,160)
    image=Image.new("RGB",(3*panel+16,h+24),(18,22,27))
    draw=ImageDraw.Draw(image)
    for i,(data,label) in enumerate(zip(frames,("Reference (-D)","Moving (+D)","Signed mean"))):
        values=np.zeros((h,w,3),np.uint8)
        values[~good]=(45,28,48)
        values[good]=np.rint(np.clip(data[good]/(2*scale)+.5,0,1)*255).astype(np.uint8)[:,None]
        ox=i*(panel+8)
        image.paste(Image.fromarray(values),(ox,24))
        draw.text((ox+4,4),label,fill="white")
        x,y=report["center_xy_px"]
        draw.ellipse((ox+x-8,y+24-8,ox+x+8,y+24+8),outline=(0,255,220))
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as stream:
        image.save(stream,format="PNG")
    return {"display_limits":[-scale,scale],"zero_display_gray":128,"shared_intensity_stretch":True}
