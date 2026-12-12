import json

import numpy as np
import pytest
from astropy.table import Table, MaskedColumn
from astropy.time import Time

from comettrace import ephemeris as eph
from comettrace.cli import main


def test_normalization():
    epochs = ["2026-01-01T00:00:00.000000", "2026-01-01T00:01:00.000000"]
    table = Table({"targetname": ["C/2025 K1 (Example)"] * 2,
                   "datetime_jd": Time(epochs[::-1], scale="utc").jd,
                   "RA": [12., 11.], "DEC": [-20., -21.],
                   "RA_rate": [3., 3.], "DEC_rate": [4., 4.]})
    table["RA_3sigma"] = MaskedColumn([1., 2.], mask=[True, False])
    rows = eph.normalize_table(table, {"designation": "C/2025 K1", "epochs_utc": epochs})
    assert rows[0]["ra_deg"] == 11.
    assert rows[0]["apparent_speed_arcsec_per_hour"] == 5.
    assert rows[0]["ra_3sigma_arcsec"] == 2.
    assert rows[1]["ra_3sigma_arcsec"] is None
    assert rows[1]["dec_3sigma_arcsec"] is None
    json.dumps(rows, allow_nan=False)
    with pytest.raises(ValueError, match="epoch"):
        eph.normalize_table(table[:1], {"designation": "C/2025 K1", "epochs_utc": epochs})


def test_fragment_guard():
    with pytest.raises(ValueError, match="exact fragment"):
        eph._check_target("C/2025 K1-A (Example)", "C/2025 K1")
    eph._check_target("C/2025 K1-A (Example)", "C/2025 K1-A")
    with pytest.raises(ValueError):
        eph._designation("C/2025 K1;CAP")


@pytest.fixture
def inputs(tmp_path):
    sequence = tmp_path / "sequence.json"
    sequence.write_text(json.dumps({"schema_version": 1, "sequence": {
        "frame_count": 1, "frames": [{"path": "light.fit", "sha256": "a"*64,
                                      "midpoint_utc": "2026-01-01T00:00:00"}],
        "stack": {"path": "stack.fit", "sha256": "b"*64,
                  "membership_status": "consistent_unconfirmed",
                  "effective_epoch_utc": None,
                  "candidate_effective_epoch_utc": "2026-01-01T00:00:00"},
        "flags": ["assumed_utc"]}}))
    config = tmp_path / "observatory.toml"
    config.write_text("[observatory]\nlatitude_deg=10\nlongitude_deg=-20\nheight_m=150\n")
    return sequence, config, tmp_path / "cache"


def test_observer_units(inputs):
    _, config, _ = inputs
    observer, timeout = eph.load_config(config)
    assert observer.horizons_location() == {"lat": 10., "lon": -20.,
                                             "elevation": .15, "body": 399}
    assert timeout == 30


def test_provisional_guard(inputs):
    with pytest.raises(ValueError, match="allow-provisional"):
        eph.predict(*inputs, comet="C/2025 K1")


def test_offline_miss(inputs, monkeypatch):
    def forbidden(*args):
        pytest.fail("Offline mode attempted network access")
    monkeypatch.setattr(eph, "fetch_horizons", forbidden)
    with pytest.raises(ValueError, match="Offline cache miss"):
        eph.predict(*inputs, comet="C/2025 K1", allow_provisional=True)


def test_fetch_cache_and_provenance(inputs, monkeypatch):
    calls = []
    def fake(request, timeout):
        calls.append(request)
        return {"rows": [{"epoch_utc": t, "targetname": "C/2025 K1 (Example)",
                          "ra_deg": 15., "dec_deg": -20.} for t in request["epochs_utc"]],
                "retrieved_utc": "2026-01-02T00:00:00+00:00"}
    monkeypatch.setattr(eph, "fetch_horizons", fake)
    options = dict(comet="C/2025 K1", allow_provisional=True)
    first = eph.predict(*inputs, **options, fetch=True)
    second = eph.predict(*inputs, **options)
    assert len(calls) == 1
    assert len(calls[0]["epochs_utc"]) == 1
    assert not first["cache_hit"] and second["cache_hit"]
    assert first["predictions"] == second["predictions"]
    assert second["predictions"][1]["epoch_status"] == "provisional_stack_epoch"
    assert "assumed_utc" in second["flags"]
    assert len(second["source_sequence_sha256"]) == 64
    cache = next(inputs[2].glob("*.json"))
    data = json.loads(cache.read_text())
    data["response"]["rows"][0]["ra_deg"] = 20.
    cache.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="integrity"):
        eph.predict(*inputs, **options)


def test_astroquery_payload_without_network(monkeypatch):
    from astroquery.jplhorizons import Horizons
    query = Horizons(id="C/2025 K1", id_type="designation",
                     location={"lat": 10., "lon": -20., "elevation": .15, "body": 399},
                     epochs=[2461041.5])
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected HTTP request")
    monkeypatch.setattr(query, "_request", forbidden)
    payload = query.ephemerides(get_query_payload=True, quantities=eph.QUANTITIES,
                                refsystem="ICRF", extra_precision=True,
                                closest_apparition=False, no_fragments=False)
    assert "DES=C/2025 K1;" in payload["COMMAND"]
    assert "CAP" not in payload["COMMAND"]
    assert "NOFRAG" not in payload["COMMAND"]
    assert payload["REF_SYSTEM"] == "ICRF"


def test_cli_offline(inputs, capsys):
    sequence, config, cache = inputs
    assert main(["ephemeris", "--comet", "C/2025 K1", "--sequence", str(sequence),
                 "--config", str(config), "--cache-dir", str(cache),
                 "--allow-provisional-epoch"]) == 3
    assert "Offline cache miss" in capsys.readouterr().err


def test_frames_only_inconclusive_stack(inputs, monkeypatch):
    sequence, _, _ = inputs
    source = json.loads(sequence.read_text())
    source["sequence"]["stack"].update(membership_status="inconclusive",
                                        candidate_effective_epoch_utc=None)
    source["sequence"]["flags"].append("overlapping_nominal_exposures")
    sequence.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="No consistent"):
        eph.predict(*inputs, comet="C/2025 K1", allow_provisional=True)
    def fake(request, timeout):
        return {"rows": [{"epoch_utc": t, "targetname": "C/2025 K1 (Example)",
                          "ra_deg": 15., "dec_deg": -20.} for t in request["epochs_utc"]]}
    monkeypatch.setattr(eph, "fetch_horizons", fake)
    options = dict(comet="C/2025 K1", frames_only=True)
    first = eph.predict(*inputs, **options, fetch=True)
    second = eph.predict(*inputs, **options)
    assert second["cache_hit"]
    assert first["predictions"] == second["predictions"]
    assert [r["kind"] for r in second["predictions"]] == ["frame"]
    assert "stack_prediction_explicitly_omitted" in second["flags"]
    assert "overlapping_nominal_exposures" in second["flags"]


def test_frames_only_mutually_exclusive(inputs):
    with pytest.raises(ValueError, match="mutually exclusive"):
        eph.predict(*inputs, comet="C/2025 K1", frames_only=True, allow_provisional=True)


def test_cli_frames_only_offline(inputs, capsys):
    sequence, config, cache = inputs
    assert main(["ephemeris", "--comet", "C/2025 K1", "--sequence", str(sequence),
                 "--config", str(config), "--cache-dir", str(cache),
                 "--frames-only"]) == 3
    assert "Offline cache miss" in capsys.readouterr().err
