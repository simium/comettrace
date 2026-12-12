import json

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from comettrace.cli import main
from comettrace.difference import fit_difference, forced_apertures, analyze_difference, _smooth
from comettrace.fitsio import sha256_file
from comettrace.registration import AlignedMaps, write_aligned


def field():
    rng=np.random.default_rng(42)
    yy,xx=np.mgrid[:384,:384]
    r=rng.normal(0,.15,xx.shape)
    m=rng.normal(0,.15,xx.shape)
    pairs=[]
    for y in range(25,370,40):
        for x in range(25,370,40):
            flux=1500+10*x
            r+=flux/(2*np.pi*1.3**2)*np.exp(-((xx-x)**2+(yy-y)**2)/(2*1.3**2))
            m+=.7*flux/(2*np.pi*1.9**2)*np.exp(-((xx-x)**2+(yy-y)**2)/(2*1.9**2))
            pairs.append({"reference_x_px":x,"reference_y_px":y,
                          "role":"holdout" if len(pairs)%4==0 else "training_inlier"})
    points=[{"x_px":152.,"y_px":168.},{"x_px":232.,"y_px":208.}]
    for data,p in zip((r,m),points):
        data+=20*np.exp(-((xx-p["x_px"])**2+(yy-p["y_px"])**2)/(2*2.5**2))
    rms=np.full(xx.shape,.15,np.float32)
    return (r.astype(np.float32),m.astype(np.float32),rms,rms.copy(),np.zeros(xx.shape,np.uint8)),pairs,points


def test_flux_psf_and_signed_source():
    arrays,pairs,points=field()
    fit,products=fit_difference(*arrays,pairs,points)
    assert fit["status"]=="accepted"
    assert fit["moving_to_reference_scale"]==pytest.approx(1/.7,rel=.05)
    assert fit["reference_kernel_sigma_px"]>fit["moving_kernel_sigma_px"]
    assert fit["holdout"]["matched_l1"]["median"]<fit["holdout"]["scaled_only_l1"]["median"]
    assert products.difference[168,152]<-5
    assert products.difference[208,232]>5
    assert products.mask[0,0]&8
    assert np.isnan(products.difference[0,0])


def test_smoothing_mask_support():
    data=np.ones((64,64),np.float32)
    valid=np.ones(data.shape,bool)
    valid[32,32]=False
    values,good=_smooth(data,valid,1.)
    assert not good[32,36] and good[32,37]
    assert not good[0,0]
    assert values[15,15]==pytest.approx(1.)


def test_too_few_stars():
    arrays,pairs,points=field()
    with pytest.raises(ValueError,match="Insufficient selected"):
        fit_difference(*arrays,pairs[:5],points)


def test_forced_signs_and_invalid():
    rng=np.random.default_rng(2)
    delta=rng.normal(size=(512,512))
    mask=np.zeros(delta.shape,np.uint8)
    points=[{"x_px":150.2,"y_px":200.3},{"x_px":350.2,"y_px":300.3}]
    yy,xx=np.mgrid[:512,:512]
    for sign,p in zip((-1,1),points):
        delta+=sign*10*np.exp(-((xx-p["x_px"])**2+(yy-p["y_px"])**2)/8)
    result=forced_apertures(delta,mask,points,230)
    assert all(r["apertures"][0]["expected_sign_score"]>5 for r in result)
    mask[200,150]=8
    assert forced_apertures(delta,mask,points,230)[0]["apertures"][0]["sum_difference"] is None


@pytest.fixture
def dataset(tmp_path):
    arrays,pairs,points=field()
    w=WCS(naxis=2)
    w.wcs.ctype=["RA---TAN","DEC--TAN"]
    w.wcs.crval=[10.,20.]
    w.wcs.crpix=[193.,193.]
    w.wcs.cdelt=[-.001,.001]
    w.wcs.radesys="ICRS"
    for i,p in enumerate(points):
        sky=w.pixel_to_world(p["x_px"],p["y_px"]).icrs
        p.update(ra_deg=float(sky.ra.deg),dec_deg=float(sky.dec.deg),in_frame=True,
                 epoch_utc=f"2026-01-0{i+1}T00:00:00",epoch_status="provisional_stack_epoch")
    source={"schema_version":1,"algorithm":{"name":"wcs_plus_robust_affine_holdout"},
            "fit":{"status":"accepted","pairs":pairs},"grid_shape":[384,384],"targetname":"synthetic",
            "mask_bits":{"reference_invalid":1,"moving_unsupported":2,"outside_training_hull":4},
            "reference_maps":{"sha256":"a"*64},"moving_maps":{"sha256":"b"*64},
            "reference_prediction_on_grid":points[0],"moving_prediction_on_grid":points[1],"flags":[]}
    maps=tmp_path/"aligned.fits"
    write_aligned(maps,AlignedMaps(*arrays),w.to_header(),source)
    source["products"]={"fits":{"path":str(maps),"sha256":sha256_file(maps)}}
    path=tmp_path/"registration.json"
    path.write_text(json.dumps(source))
    return path,maps,source


def test_cli_products_and_provenance(dataset,tmp_path):
    path,maps,_=dataset
    out,product,preview=(tmp_path/n for n in ("d.json","d.fits","d.png"))
    args=["difference","--registration",str(path),"--output",str(out),"--products",str(product),
          "--preview",str(preview),"--control-radius","180"]
    before=sha256_file(maps)
    assert main(args)==0
    report=json.loads(out.read_text())
    assert report["aligned_maps"]["sha256"]==before==sha256_file(maps)
    assert report["products"]["fits"]["sha256"]==sha256_file(product)
    assert report["products"]["preview"]["sha256"]==sha256_file(preview)
    with fits.open(product,checksum=True) as hdul:
        assert [h.name for h in hdul]==["PRIMARY","REF_MATCH","MOV_MATCH","DIFFERENCE","MASK"]
        assert all(h.verify_checksum()==1 for h in hdul)
        assert hdul["DIFFERENCE"].data[168,152]<0
    assert main(args)==3


def test_hash_guard(dataset):
    path,maps,_=dataset
    with maps.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError,match="SHA-256"):
        analyze_difference(path)


def test_rejected_registration(dataset):
    path,_,source=dataset
    source["fit"]["status"]="rejected"
    path.write_text(json.dumps(source))
    with pytest.raises(ValueError,match="accepted"):
        analyze_difference(path)


def test_control_radius_guard(dataset):
    path,_,_=dataset
    with pytest.raises(ValueError,match="Control radius"):
        analyze_difference(path,control_radius=10)


def test_holdout_quality_gate():
    arrays,pairs,points=field()
    # Different photometric response on held-out stars only. Training scale
    # remains unchanged; the held-out residuals must reject the global model.
    r,m,rr,mr,mask=arrays
    for p in pairs:
        if p["role"]=="holdout":
            x,y=p["reference_x_px"],p["reference_y_px"]
            m[y-8:y+9,x-8:x+9]*=2.5
    fit,_=fit_difference(r,m,rr,mr,mask,pairs,points)
    assert fit["status"]=="rejected"
    assert "large_heldout_flux_mismatch" in fit["rejection_reasons"]
