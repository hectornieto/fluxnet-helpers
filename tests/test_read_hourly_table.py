"""fluxnet_io.read_hourly_table: on the FLUXNET csv given with --fluxnet-csv, and on small synthetic files
for the cases a real file may or may not have (no NETRAD, no radiation components, no G, empty file)."""
import warnings

import numpy as np
import pandas as pd
import pytest

from fluxnet_helpers import fluxnet_io, meteo_utils as met


# ------------------------------------------------------------------ on a real FLUXNET file
def test_same_records_and_missing_values(raw, table):
    assert len(table) == len(raw)
    num = table.select_dtypes("number")
    assert not (num == -9999).any(axis=None)


def test_units_are_kelvin_and_mb(raw, table):
    np.testing.assert_allclose(table["TA_F"], raw["TA_F"] + 273.15, equal_nan=True)
    np.testing.assert_allclose(table["PA_F"], raw["PA_F"] * 10, equal_nan=True)
    # units: the bulk of the data must be in K and mb; isolated bad records are a data issue, reported
    ta, pa = table["TA_F"].dropna(), table["PA_F"].dropna()
    assert ta.between(200, 340).mean() > 0.999 and 250 < ta.median() < 320          # K
    assert pa.between(500, 1100).mean() > 0.999 and 600 < pa.median() < 1080        # mb (= hPa)
    for name, x, lo, hi in (("TA_F", ta, 200, 340), ("PA_F", pa, 500, 1100)):
        bad = table.loc[x.index[~x.between(lo, hi)], ["TIMESTAMP", name]]
        if len(bad):
            warnings.warn(f"{len(bad)} implausible {name} records in the file:\n{bad.to_string()}")


def test_timestamp_is_the_centre_of_a_regular_period(raw, table):
    start = pd.to_datetime(raw["TIMESTAMP_START"].astype("int64").astype(str), format="%Y%m%d%H%M")
    end = pd.to_datetime(raw["TIMESTAMP_END"].astype("int64").astype(str), format="%Y%m%d%H%M")
    assert (table["TIMESTAMP_START"] == start).all() and (table["TIMESTAMP_END"] == end).all()
    assert (table["TIMESTAMP"] == start + (end - start) / 2).all()
    step = (end - start).unique()
    assert len(step) == 1 and step[0] in (pd.Timedelta("30min"), pd.Timedelta("1h"))
    assert (table["TIMESTAMP"].diff().dropna() == step[0]).all()            # no gaps or duplicates
    assert (table["DATE"] == table["TIMESTAMP"].dt.date).all()
    assert table["TIMESTAMP"].iloc[0] == table["TIMESTAMP"].iloc[0].normalize() + step[0] / 2


def test_vapour_pressure_and_energy_balance_flag(table):
    es = met.calc_vapor_pressure(table["TA_F"].to_numpy())
    np.testing.assert_allclose(table["EA_F"], es - table["VPD_F"], equal_nan=True)
    ok = table["VPD_F"].notna()
    assert (table.loc[ok, "EA_F"] <= es[ok.to_numpy()] + 1e-9).all()
    expected = np.isfinite(table[["NETRAD", "G_F_MDS", "LE_F_MDS", "H_F_MDS"]].to_numpy(float)).all(axis=1)
    assert (table["ALL_EB"].to_numpy() == expected).all()


def test_netrad_from_the_file_or_from_its_components(csv_path, raw, table):
    if "NETRAD" in raw:
        np.testing.assert_allclose(table["NETRAD"], raw["NETRAD"], equal_nan=True)
    comps = ["SW_IN_F", "LW_IN_F", "SW_OUT", "LW_OUT"]
    if not set(comps) <= set(raw.columns):
        pytest.skip("the file has no radiation components")
    t = fluxnet_io.read_hourly_table(str(csv_path), use_radiation_components=True)
    np.testing.assert_allclose(t["NETRAD"], raw.SW_IN_F + raw.LW_IN_F - raw.SW_OUT - raw.LW_OUT, equal_nan=True)


# ------------------------------------------------------------------ synthetic files
def _hh_csv(tmp_path, drop=(), n=96):
    start = pd.date_range("2020-06-01", periods=n, freq="30min")
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "TIMESTAMP_START": start.strftime("%Y%m%d%H%M"),
        "TIMESTAMP_END": (start + pd.Timedelta("30min")).strftime("%Y%m%d%H%M"),
        "TA_F": 15 + rng.normal(size=n), "PA_F": 100.0, "VPD_F": 5.0,
        "SW_IN_F": 400.0, "LW_IN_F": 300.0, "SW_OUT": 60.0, "LW_OUT": 380.0,
        "NETRAD": 250.0, "G_F_MDS": 20.0, "LE_F_MDS": 120.0, "H_F_MDS": 80.0})
    df.loc[3, "LE_F_MDS"] = -9999
    f = tmp_path / "hh.csv"
    df.drop(columns=list(drop)).to_csv(f, index=False)
    return str(f)


def test_missing_netrad_is_computed_from_components(tmp_path):
    t = fluxnet_io.read_hourly_table(_hh_csv(tmp_path, drop=["NETRAD"]))
    np.testing.assert_allclose(t["NETRAD"], 400 + 300 - 60 - 380)


def test_no_netrad_and_no_components_gives_nan(tmp_path, caplog):
    t = fluxnet_io.read_hourly_table(_hh_csv(tmp_path, drop=["NETRAD", "LW_OUT"]))
    assert t["NETRAD"].isna().all() and not t["ALL_EB"].any()
    assert "No FLUXNET net radiation components" in caplog.text


def test_missing_ground_heat_flux(tmp_path):
    t = fluxnet_io.read_hourly_table(_hh_csv(tmp_path, drop=["G_F_MDS"]))
    assert t["G_F_MDS"].isna().all() and not t["ALL_EB"].any()
    t = fluxnet_io.read_hourly_table(_hh_csv(tmp_path, drop=["G_F_MDS"]), check_ground_heat_flux=False)
    assert "G_F_MDS" not in t and not t["ALL_EB"].any()


def test_all_eb_and_missing_values(tmp_path):
    t = fluxnet_io.read_hourly_table(_hh_csv(tmp_path))
    assert np.isnan(t.loc[3, "LE_F_MDS"]) and not t.loc[3, "ALL_EB"]
    assert t["ALL_EB"].sum() == len(t) - 1
    assert t["TIMESTAMP"].iloc[0] == pd.Timestamp("2020-06-01 00:15")


def test_empty_file_returns_none(tmp_path):
    f = tmp_path / "empty.csv"
    pd.read_csv(_hh_csv(tmp_path)).iloc[:0].to_csv(f, index=False)
    assert fluxnet_io.read_hourly_table(str(f)) is None
