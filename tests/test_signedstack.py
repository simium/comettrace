import json

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from comettrace.cli import main
from comettrace.cometstack import INPUT_MASK
from comettrace.difference import DifferenceMaps, write_products
from comettrace.fitsio import sha256_file
from comettrace.signedstack import CONVENTION, analyze_signedstack, stack_signed, _correlation


def field():
    rng=np.random.default_rng(42)
    yy,xx=np.mgrid[:640,:640]
    r=rng.normal(0,.5,xx.shape)
    m=rng.normal(0,.5,xx.shape)
    points=[{"x_px":210.25,"y_px":300.5,"in_frame":True},
            {"x_px":430.6,"y_px":330.2,"in_frame":True}]
    stationary=100*np.exp(-((xx-320)**2+(yy-300)**2)/(2*1.5**2))
    r+=stationary
    m+=stationary
    for data,p in zip((r,m),points):
        data+=15*np.exp(-((xx-p["x_px"])**2+(yy-p["y_px"])**2)/(2*3**2))
    return r.astype(np.float32),m.astype(np.float32),np.zeros(xx.shape,np.uint8),points


def test_signed_recovery():
    r,m,mask,p=field()
    report,maps=stack_signed(m-r,mask,p,radius=64,control_radius=240)
    assert maps["REF_SIGNED"][64,64]>12
    assert maps["MOV_SIGNED"][64,64]>12
    assert maps["STACK"][64,64]>12
    assert maps["COUNT"][64,64]==2
    assert report["forced_apertures"][1]["stack"]["empirical_score"]>5
    assert np.allclose(maps["STACK"],(maps["REF_SIGNED"]+maps["MOV_SIGNED"])/2,equal_nan=True)
    assert report["coverage"]["joint_valid_fraction"]==1


def test_wrong_sign_not_recovered():
    r,m,mask,p=field()
    _,maps=stack_signed(r-m,mask,p,radius=64,control_radius=240)
    assert maps["STACK"][64,64]<-12


def test_stationary_only_cancels():
    r,_,mask,p=field()
    report,maps=stack_signed(r-r,mask,p,radius=64,control_radius=240)
    assert np.nanmax(np.abs(maps["STACK"]))==0
    assert report["forced_apertures"][0]["stack"]["empirical_score"] is None
    assert report["forced_apertures"][0]["stack"]["status"]=="degenerate_controls"


def test_opposite_prediction_guard():
    r,m,mask,p=field()
    report,maps=stack_signed(m-r,mask,p,radius=240,control_radius=256)
    x=240+round(p[1]["x_px"]-p[0]["x_px"])
    y=240+round(p[1]["y_px"]-p[0]["y_px"])
    assert maps["MASK"][y,x]&4
    assert np.isnan(maps["STACK"][y,x])
    assert report["coverage"]["opposite_prediction_excluded_pixels"]>0
    assert maps["MASK"][240,240]==0


def test_predictions_too_close():
    r,m,mask,p=field()
    p[1]["x_px"]=p[0]["x_px"]+50
    with pytest.raises(ValueError,match="too close"):
        stack_signed(m-r,mask,p,radius=64,control_radius=240)


def test_partial_support():
    r,m,mask,p=field()
    mask[300,210]=8
    report,maps=stack_signed(m-r,mask,p,radius=64,control_radius=240)
    assert maps["COUNT"][64,64]==1
    assert maps["MASK"][64,64]==1
    assert np.isnan(maps["STACK"][64,64])
    assert report["forced_apertures"][0]["stack"]["status"]=="incomplete_coverage"


def test_paired_correlation():
    x=np.arange(200,dtype=float)
    assert _correlation(np.column_stack((x,-x)))==pytest.approx(-1)
    assert _correlation(np.ones((200,2))) is None
    assert _correlation(np.ones((10,2))) is None


@pytest.fixture
def dataset(tmp_path):
    r,m,mask,points=field()
    w=WCS(naxis=2)
    w.wcs.ctype=["RA---TAN","DEC--TAN"]
    w.wcs.crval=[10.,20.]
    w.wcs.crpix=[321.,321.]
    w.wcs.cdelt=[-.001,.001]
    w.wcs.radesys="ICRS"
    for i,p in enumerate(points):
        sky=w.pixel_to_world(p["x_px"],p["y_px"]).icrs
        p.update(ra_deg=float(sky.ra.deg),dec_deg=float(sky.dec.deg),
                 epoch_utc=f"2026-01-0{i+1}T00:00:00",epoch_status="provisional_stack_epoch")
    source={"schema_version":1,"algorithm":{"name":"global_gaussian_psf_relative_flux_difference"},
            "fit":{"status":"accepted","moving_to_reference_scale":1.},
            "difference_convention":CONVENTION,"mask_bits":INPUT_MASK,
            "aligned_maps":{"sha256":"a"*64},"grid_shape":[640,640],
            "targetname":"synthetic","predictions":points,"flags":[]}
    maps=tmp_path/"matched.fits"
    write_products(maps,DifferenceMaps(r,m,m-r,mask),w.to_header(),source)
    source["products"]={"fits":{"path":str(maps),"sha256":sha256_file(maps)}}
    path=tmp_path/"difference.json"
    path.write_text(json.dumps(source))
    return path,maps,source


def test_cli_products_and_provenance(dataset,tmp_path):
    path,maps,_=dataset
    out,product,preview=(tmp_path/n for n in ("signed.json","signed.fits","signed.png"))
    args=["signedstack","--difference",str(path),"--radius","64","--control-radius","240",
          "--output",str(out),"--products",str(product),"--preview",str(preview)]
    before=sha256_file(maps)
    assert main(args)==0
    report=json.loads(out.read_text())
    assert report["matched_maps"]["sha256"]==before==sha256_file(maps)
    assert report["products"]["fits"]["sha256"]==sha256_file(product)
    assert report["products"]["preview"]["sha256"]==sha256_file(preview)
    with fits.open(product,checksum=True) as hdul:
        assert [h.name for h in hdul]==["PRIMARY","REF_SIGNED","MOV_SIGNED","STACK","COUNT","MASK"]
        assert all(h.verify_checksum()==1 for h in hdul)
        assert hdul[0].header["REFSIGN"]==-1
        assert hdul["STACK"].data[64,64]>12
        assert not WCS(hdul["STACK"].header).has_celestial
    old=out.read_bytes()
    assert main(args)==3
    assert out.read_bytes()==old


def test_hash_guard(dataset):
    path,maps,_=dataset
    with maps.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError,match="SHA-256"):
        analyze_signedstack(path)


def test_convention_guard(dataset):
    path,_,source=dataset
    source["difference_convention"]="reference_minus_moving"
    path.write_text(json.dumps(source))
    with pytest.raises(ValueError,match="convention"):
        analyze_signedstack(path)


def test_rejected_difference(dataset):
    path,_,source=dataset
    source["fit"]["status"]="rejected"
    path.write_text(json.dumps(source))
    with pytest.raises(ValueError,match="accepted"):
        analyze_signedstack(path)
