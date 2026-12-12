import json

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from comettrace.background import BackgroundProducts, write_products
from comettrace.cli import main
from comettrace.fitsio import sha256_file
from comettrace.registration import (apply_affine, fit_registration, match_stars,
                                     extract_stars, resample, wcs_map)
from comettrace.vetting import MASK_SCHEMA


def grid():
    yy, xx = np.mgrid[25:240:30, 25:240:30]
    return np.column_stack((xx.ravel(), yy.ravel())).astype(float)


def wcs(crpix=(129.,129.), angle=0):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN","DEC--TAN"]
    w.wcs.crval = [10.,20.]
    w.wcs.crpix = crpix
    a = np.deg2rad(angle)
    w.wcs.cd = .001*np.array([[-np.cos(a),np.sin(a)],[np.sin(a),np.cos(a)]])
    w.wcs.radesys = "ICRS"
    return w


def test_affine_holdout_and_outlier():
    p = grid()
    matrix = np.array([[1.001,.002],[-.001,.999]])
    offset = np.array([1.2,-.8])
    q = apply_affine(p,matrix,offset)
    # Outlier in a known training pair, not a held-out pair.
    index = np.random.default_rng(42).permutation(len(p))[len(p)//4]
    q[index] += [4,-3]
    fit = fit_registration(p,p,q,(256,256))
    assert fit["status"] == "accepted"
    assert fit["training_rejected_count"] == 1
    assert np.asarray(fit["matrix"]) == pytest.approx(matrix)
    assert fit["offset_px"] == pytest.approx(offset)
    assert fit["holdout_after"]["p90_px"] < 1e-8
    assert sum(r["role"]=="holdout" for r in fit["pairs"]) == fit["holdout_count"]


def test_reject_bad_holdout():
    p = grid()
    q = p+1
    order = np.random.default_rng(42).permutation(len(p))
    q[order[:len(p)//4]] += [4,4]
    fit = fit_registration(p,p,q,(256,256))
    assert fit["status"] == "rejected"
    assert "holdout_p90_above_limit" in fit["rejection_reasons"]


def test_reject_too_few():
    p = grid()[:10]
    with pytest.raises(ValueError,match="24"):
        fit_registration(p,p,p,(256,256))


def test_unique_matching():
    r = np.array([[10.,10.],[30.,30.],[50.,50.]])
    m = np.array([[11.,10.],[29.,30.],[50.,49.],[51.,50.]])
    a,b = match_stars(r,r,m,3)
    assert a.tolist()==[0,1]
    assert b.tolist()==[0,1]


def field(points):
    rng = np.random.default_rng(4)
    yy,xx = np.mgrid[:256,:256]
    data = rng.normal(0,.1,xx.shape)
    for x,y in points:
        data += 150*np.exp(-((xx-x)**2+(yy-y)**2)/(2*1.2**2))
    return data.astype(np.float32),np.ones(xx.shape,np.float32),np.zeros(xx.shape,np.uint8)


def test_star_selection_excludes_target_and_invalid():
    data,rms,mask = field([(40,40),(90,90),(150,150)])
    mask[150,150]=1
    stars = extract_stars(data,rms,mask,x=40,y=40,exclude_radius=16)
    assert stars.shape == (1,2)
    assert stars[0] == pytest.approx([90,90],abs=.1)


def test_resample_and_hull():
    p = grid()
    fit = fit_registration(p,p,p+[1.25,2.5],(256,256))
    yy,xx = np.mgrid[:256,:256]
    d = (xx+2*yy).astype(np.float32)
    r = np.ones_like(d)
    m = np.zeros(d.shape,np.uint8)
    m[103,102]=1
    a = resample((d,r,np.zeros_like(m)),(d,r,m),wcs(),wcs(),fit,chunk_rows=37)
    assert a.moving[80,80] == pytest.approx(80+1.25+2*(80+2.5),abs=1e-4)
    assert a.mask[100,100]&2
    assert a.mask[0,0]&4
    assert np.isnan(a.moving[0,0])
    assert np.isnan(a.moving[100,100])


def make_report(tmp_path,name,w,points,digest,epoch):
    data,rms,mask = field(points)
    maps = tmp_path/(name+".fits")
    write_products(maps,BackgroundProducts(np.zeros_like(data),data,rms,mask),w.to_header(),digest)
    sky = w.pixel_to_world(45.,45.).icrs
    source = {"schema_version":1,"mask_bits":MASK_SCHEMA,
              "algorithm":{"name":"photutils_background2d_two_pass"},
              "targetname":"synthetic","flags":[],
              "image":{"sha256":digest,"width":256,"height":256},
              "prediction":{"x_px":45.,"y_px":45.,"ra_deg":float(sky.ra.deg),"dec_deg":float(sky.dec.deg),
                            "epoch_utc":epoch,"epoch_status":"provisional_stack_epoch","in_frame":True},
              "products":{"fits":{"path":str(maps),"sha256":sha256_file(maps)}}}
    path=tmp_path/(name+".json")
    path.write_text(json.dumps(source))
    return path,maps


@pytest.fixture
def dataset(tmp_path):
    p=grid()
    rw,mw=wcs(),wcs((134.,126.),2)
    q=wcs_map(p,rw,mw)+[1.3,-.7]
    ref,rf=make_report(tmp_path,"ref",rw,p,"a"*64,"2026-01-01T00:00:00")
    mov,mf=make_report(tmp_path,"mov",mw,q,"b"*64,"2026-01-02T00:00:00")
    return ref,mov,rf,mf


def test_cli_rotated_wcs_products(dataset,tmp_path):
    ref,mov,rf,mf=dataset
    out,products,preview=tmp_path/"reg.json",tmp_path/"reg.fits",tmp_path/"reg.png"
    args=["register","--reference",str(ref),"--moving",str(mov),"--exclude-radius","16",
          "--output",str(out),"--products",str(products),"--preview",str(preview)]
    assert main(args)==0
    report=json.loads(out.read_text())
    assert report["fit"]["status"]=="accepted"
    assert report["fit"]["holdout_after"]["p90_px"]<.3
    assert report["coverage"]["joint_valid_fraction"]>.4
    assert report["products"]["fits"]["sha256"]==sha256_file(products)
    with fits.open(products,checksum=True) as hdul:
        assert [h.name for h in hdul]==["PRIMARY","REF_RESID","MOV_RESID","REF_RMS","MOV_RMS","MASK"]
        assert all(h.verify_checksum()==1 for h in hdul)
        assert hdul["MOV_RESID"].shape==(256,256)
        assert hdul["MASK"].data.dtype==np.uint8
    before=out.read_bytes()
    assert main(args)==3
    assert out.read_bytes()==before


def test_hash_guard(dataset):
    ref,mov,_,mf=dataset
    with mf.open("ab") as stream:
        stream.write(b"changed")
    assert main(["register","--reference",str(ref),"--moving",str(mov)])==3


def test_same_image_guard(dataset):
    ref,_,_,_=dataset
    assert main(["register","--reference",str(ref),"--moving",str(ref)])==3
