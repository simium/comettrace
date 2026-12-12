import json

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image

from comettrace.blink import analyze_blink, crop_bounds, render_pixels
from comettrace.cli import main
from comettrace.fitsio import sha256_file
from comettrace.registration import AlignedMaps, write_aligned


def test_crop_contains_both_predictions():
    points = [{"x_px": 20.2, "y_px": 30.3, "in_frame": True},
              {"x_px": 70.7, "y_px": 80.4, "in_frame": True}]
    assert crop_bounds((100, 100), points, margin=10) == (10, 20, 82, 92)
    assert crop_bounds((100, 100), points, "full") == (0, 0, 100, 100)


def test_crop_clipped_and_outside():
    p = {"x_px": 1., "y_px": 2., "in_frame": True}
    assert crop_bounds((100,100), [p,p], margin=10) == (0,0,12,13)
    with pytest.raises(ValueError, match="outside"):
        crop_bounds((100,100), [p,dict(p,in_frame=False)])


def test_fixed_and_normalized_contrast():
    d = np.full((8,8), 4.)
    a = np.full_like(d, 2.)
    b = np.full_like(d, 4.)
    m = np.zeros(d.shape, np.uint8)
    fixed, stats = render_pixels(d,d,a,b,m,contrast="fixed")
    assert fixed[0].tobytes() == fixed[1].tobytes()
    assert stats["shared_pixel_rms_scale"] == 3
    normal, _ = render_pixels(d,d,a,b,m)
    assert normal[0].getpixel((0,0))[0] > normal[1].getpixel((0,0))[0]


def test_common_mask_and_invalid():
    d = np.ones((8,8))
    b = d.copy()
    b[1,2] = np.nan
    m = np.zeros(d.shape,np.uint8)
    m[2,3] = 4
    frames, stats = render_pixels(d,b,d,d,m)
    for f in frames:
        assert f.getpixel((2,1)) == (45,28,48)
        assert f.getpixel((3,2)) == (45,28,48)
    assert stats["joint_valid_pixels"] == 62


def test_no_valid_pixels():
    d = np.ones((8,8))
    with pytest.raises(ValueError,match="No jointly valid"):
        render_pixels(d,d,d,d,np.ones(d.shape,np.uint8))


@pytest.fixture
def dataset(tmp_path):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN","DEC--TAN"]
    w.wcs.crval = [10.,20.]
    w.wcs.crpix = [65.,65.]
    w.wcs.cdelt = [-.001,.001]
    w.wcs.radesys = "ICRS"
    r = np.zeros((128,128),np.float32)
    m = r.copy()
    r[35,30] = m[35,30] = 6.
    r[60,50] = m[80,90] = 7.
    rms = np.ones_like(r)
    mask = np.zeros(r.shape,np.uint8)
    def point(x,y,epoch):
        s=w.pixel_to_world(x,y).icrs
        return {"x_px":x,"y_px":y,"ra_deg":float(s.ra.deg),"dec_deg":float(s.dec.deg),
                "epoch_utc":epoch,"epoch_status":"provisional_stack_epoch","in_frame":True}
    source = {"schema_version":1,"algorithm":{"name":"wcs_plus_robust_affine_holdout"},
              "fit":{"status":"accepted"},"grid_shape":[128,128],"targetname":"synthetic <test>",
              "mask_bits":{"reference_invalid":1,"moving_unsupported":2,"outside_training_hull":4},
              "reference_maps":{"sha256":"a"*64},"moving_maps":{"sha256":"b"*64},
              "reference_prediction_on_grid":point(50.,60.,"2026-01-01T00:00:00"),
              "moving_prediction_on_grid":point(90.,80.,"2026-01-02T00:00:00"),"flags":[]}
    maps=tmp_path/"aligned.fits"
    write_aligned(maps,AlignedMaps(r,m,rms,rms,mask),w.to_header(),source)
    source["products"]={"fits":{"path":str(maps),"sha256":sha256_file(maps)}}
    path=tmp_path/"registration.json"
    path.write_text(json.dumps(source))
    return path,maps,source


def test_moving_source_and_stationary_star(dataset):
    path,_,_=dataset
    report, frames=analyze_blink(path,region="full",contrast="fixed")
    assert frames[0].getpixel((30,35))==frames[1].getpixel((30,35))
    assert frames[0].getpixel((50,60))[0]>frames[1].getpixel((50,60))[0]
    assert frames[1].getpixel((90,80))[0]>frames[0].getpixel((90,80))[0]
    assert report["predictions"][0]["joint_valid"]


def test_cli_gif_html_and_provenance(dataset,tmp_path):
    path,maps,_=dataset
    gif,viewer,report=(tmp_path/n for n in ("blink.gif","blink.html","blink.json"))
    args=["blink","--registration",str(path),"--region","predictions","--margin","20",
          "--interval-ms","700","--output",str(gif),"--html",str(viewer),"--report",str(report)]
    before=sha256_file(maps)
    assert main(args)==0
    data=json.loads(report.read_text())
    assert data["aligned_maps"]["sha256"]==before==sha256_file(maps)
    assert data["products"]["gif"]["sha256"]==sha256_file(gif)
    with Image.open(gif) as im:
        assert im.n_frames==2
        assert im.info["loop"]==0 and im.info["duration"]==700
        im.seek(1)
        assert im.info["duration"]==700
    text=viewer.read_text()
    assert text.count("data:image/png;base64,")==2
    assert "synthetic &lt;test&gt;" in text and "synthetic <test>" not in text
    assert "setInterval" in text
    old=gif.read_bytes()
    assert main(args)==3
    assert gif.read_bytes()==old


def test_hash_guard(dataset):
    path,maps,_=dataset
    with maps.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError,match="SHA-256"):
        analyze_blink(path)


def test_rejected_registration(dataset):
    path,_,source=dataset
    source["fit"]["status"]="rejected"
    path.write_text(json.dumps(source))
    with pytest.raises(ValueError,match="accepted"):
        analyze_blink(path)


def test_interval_guard(dataset):
    path,_,_=dataset
    with pytest.raises(ValueError,match="Interval"):
        analyze_blink(path,interval_ms=705)
