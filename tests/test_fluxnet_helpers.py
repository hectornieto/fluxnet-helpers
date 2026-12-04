"""Data-free tests of fluxnet_helpers: weather functions and the daily tables of fluxnet_io."""
import numpy as np
import pandas as pd
import pytest


def test_meteo_utils_new_functions_have_no_undefined_names():
    from fluxnet_helpers import meteo_utils as met
    cp = float(met.calc_c_p(1013.25, 15.0))                     # moist air, ~1.01 kJ kg-1 K-1
    assert 1003.5 < cp < 1020
    g = float(met.mol_to_ms(1.0, 293.15, 1013.25))              # 1 mol m-2 s-1 at 20 degC, 1 atm -> 0.024 m s-1
    assert g == pytest.approx(0.0240, rel=0.01)
    assert float(met.calc_delta_vapor_pressure(293.15)) == pytest.approx(0.1447, rel=0.01)   # kPa K-1


def _daily_csv(tmp_path, with_rad=True):
    n = 20
    rng = np.random.default_rng(1)
    df = pd.DataFrame({
        "TIMESTAMP": pd.date_range("2008-06-01", periods=n).strftime("%Y%m%d"),
        "TA_F": 15 + rng.normal(size=n), "PA_F": np.full(n, 100.0), "VPD_F": np.full(n, 5.0),
        "G_F_MDS": rng.uniform(0, 5, n), "H_F_MDS": rng.uniform(20, 60, n), "LE_F_MDS": rng.uniform(40, 90, n),
        "LE_CORR": rng.uniform(50, 100, n), "H_CORR": rng.uniform(30, 70, n),
        "LE_CORR_JOINTUNC": np.full(n, 7.0), "LE_RANDUNC": np.full(n, 3.0),
        "SWC_F_MDS_1": rng.uniform(0.1, 0.4, n), "SWC_F_MDS_2": rng.uniform(0.1, 0.4, n),
    })
    df["NETRAD"] = df.G_F_MDS + df.H_F_MDS + df.LE_F_MDS + rng.normal(0, 10, n) if with_rad else np.nan
    f = tmp_path / "dd.csv"
    df.to_csv(f, index=False)
    return str(f)


def test_swc_daily_table_computes_swc_and_smdi(tmp_path):
    from fluxnet_helpers import fluxnet_io
    out = fluxnet_io.swc_daily_table(_daily_csv(tmp_path))
    assert list(out.columns) == ["DATE", "SWC", "SMDI"]
    assert np.isfinite(out["SWC"]).all() and 0.1 < out["SWC"].mean() < 0.4


def test_et_daily_table_ensemble_excludes_uncertainty_columns(tmp_path):
    from fluxnet_helpers import fluxnet_io
    out = fluxnet_io.et_daily_table(_daily_csv(tmp_path))
    assert out.columns.is_unique
    members = out[["ET_F_MDS", "ET_RES", "ET_BR", "ET_CORR"]]
    np.testing.assert_allclose(out["ET_ENS_UNC"], np.nanstd(members, axis=1))
    assert (out["ET_CORR_JOINTUNC"] < out["ET_CORR"]).all() and (out["ET_RANDUNC"] > 0).all()


def test_et_daily_table_same_columns_without_closure_terms(tmp_path):
    from fluxnet_helpers import fluxnet_io
    ok = fluxnet_io.et_daily_table(_daily_csv(tmp_path))
    nan = fluxnet_io.et_daily_table(_daily_csv(tmp_path, with_rad=False))
    assert list(nan.columns) == list(ok.columns)
    assert nan["ET_RES"].isna().all() and nan["ET_F_MDS"].notna().all()
