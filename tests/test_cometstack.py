import json

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from comettrace.cli import main
from comettrace.cometstack import (INPUT_MASK, analyze_cometstack, choose_weights,
                                   shift_cutout, stack_nights)
from comettrace.difference import DifferenceMaps, write_products
from comettrace.fitsio import sha256_file


def test_fractional_shift():
    yy,xx=np.mgrid[:80,:80]
    data=(xx+2*yy).astype(np.float32)
    cut,valid=shift_cutout(data,np.zeros(data.shape,np.uint8),30.25,40.5,8)
    assert valid.all()
    assert cut[8,8]==pytest.approx(111.25)
    assert cut[10,7]==pytest.approx(114.25)


def test_mask_and_edge():
    data=np.ones((32,32),np.float32)
    mask=np.zeros(data.shape,np.uint8)
    mask[5,5]=8
    cut,valid=shift_cutout(data,mask,4.5,4.5,8)
    assert not valid[8,8]
    assert np.isnan(cut[8,8])
    assert not valid[0,0]
    assert valid[10,10]


def test_weights():
    rng=np.random.default_rng(42)
    a=rng.normal(size=500)
    controls=np.column_stack((a,2*a))
    w,info=choose_weights(controls,"empirical")
    assert w==pytest.approx([.8,.2])
    assert info["aperture_radius_px"]==5
    with pytest.raises(ValueError,match="Insufficient"):
        choose_weights(controls[:10],"empirical")


def field():
    rng=np.random.default_rng(42)
    yy,xx=np.mgrid[:640,:640]
    r=rng.normal(0,1,xx.shape)
    m=rng.normal(0,2,xx.shape)
    points=[{"x_px":260.25,"y_px":300.5,"in_frame":True},
            {"x_px":370.6,"y_px":330.2,"in_frame":True}]
    for data,p in zip((r,m),points):
        data+=15*np.exp(-((xx-p["x_px"])**2+(yy-p["y_px"])**2)/(2*3**2))
        data+=100*np.exp(-((xx-320)**2+(yy-300)**2)/(2*1.5**2))
    return r.astype(np.float32),m.astype(np.float32),np.zeros(xx.shape,np.uint8),points


def test_moving_source_centered():
    r,m,mask,points=field()
    report,maps=stack_nights(r,m,mask,points,radius=64,control_radius=240)
    assert maps["STACK"].shape==(129,129)
    assert maps["STACK"][64,64]>12
    assert maps["COUNT"][64,64]==2
    assert report["coverage"]["center_joint_valid"]
    assert report["forced_apertures"][1]["stack"]["empirical_score"]>5
    assert np.allclose(maps["STACK"],(maps["REF_COMET"]+maps["MOV_COMET"])/2,equal_nan=True)
    # A stationary star shifts to different positions in the two cutouts.
    assert maps["REF_COMET"][64,124]>50
    assert maps["MOV_COMET"][64,124]<10
    assert maps["STACK"][64,124]<maps["REF_COMET"][64,124]


def test_empirical_stack():
    r,m,mask,points=field()
    report,maps=stack_nights(r,m,mask,points,radius=64,control_radius=240,weight_mode="empirical")
    assert report["weights"]["reference"]>report["weights"]["moving"]
    a=report["weights"]["reference"]
    b=report["weights"]["moving"]
    assert np.allclose(maps["STACK"],a*maps["REF_COMET"]+b*maps["MOV_COMET"],equal_nan=True)


def test_partial_support_not_single_epoch_stack():
    r,m,mask,points=field()
    mask[300,260]=8
    report,maps=stack_nights(r,m,mask,points,radius=64,control_radius=240)
    assert maps["COUNT"][64,64]==1
    assert maps["MASK"][64,64]==1
    assert np.isnan(maps["STACK"][64,64])
    assert report["forced_apertures"][0]["stack"]["sum_residual"] is None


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
            "mask_bits":INPUT_MASK,"aligned_maps":{"sha256":"a"*64},
            "grid_shape":[640,640],"targetname":"synthetic","predictions":points,"flags":[]}
    maps=tmp_path/"matched.fits"
    write_products(maps,DifferenceMaps(r,m,m-r,mask),w.to_header(),source)
    source["products"]={"fits":{"path":str(maps),"sha256":sha256_file(maps)}}
    path=tmp_path/"difference.json"
    path.write_text(json.dumps(source))
    return path,maps,source


def test_cli_and_products(dataset,tmp_path):
    path,maps,_=dataset
    out,product,preview=(tmp_path/n for n in ("stack.json","stack.fits","stack.png"))
    args=["cometstack","--difference",str(path),"--radius","64","--control-radius","240",
          "--output",str(out),"--products",str(product),"--preview",str(preview)]
    before=sha256_file(maps)
    assert main(args)==0
    report=json.loads(out.read_text())
    assert report["matched_maps"]["sha256"]==before==sha256_file(maps)
    assert report["products"]["fits"]["sha256"]==sha256_file(product)
    assert report["products"]["preview"]["sha256"]==sha256_file(preview)
    with fits.open(product,checksum=True) as hdul:
        assert [h.name for h in hdul]==["PRIMARY","REF_COMET","MOV_COMET","STACK","COUNT","MASK"]
        assert all(h.verify_checksum()==1 for h in hdul)
        assert not WCS(hdul["STACK"].header).has_celestial
        assert hdul["STACK"].header["CRPIX1"]==65
        assert hdul["STACK"].data[64,64]>12
    old=out.read_bytes()
    assert main(args)==3
    assert out.read_bytes()==old


def test_hash_guard(dataset):
    path,maps,_=dataset
    with maps.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError,match="SHA-256"):
        analyze_cometstack(path)


def test_rejected_difference(dataset):
    path,_,source=dataset
    source["fit"]["status"]="rejected"
    path.write_text(json.dumps(source))
    with pytest.raises(ValueError,match="accepted"):
        analyze_cometstack(path)


def test_radius_guard():
    r,m,mask,points=field()
    with pytest.raises(ValueError,match="Control radius"):
        stack_nights(r,m,mask,points,radius=128,control_radius=100)
