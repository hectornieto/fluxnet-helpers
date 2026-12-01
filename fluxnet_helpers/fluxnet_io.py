import numpy as np
import pandas as pd
from . import meteo_utils as met
from . import energy_balance_correction as ebc
from . import drought_indices as di
import logging
logger = logging.getLogger(__name__)


def _all_energy_balance(ec_df):
    """True where NETRAD, G_F_MDS, LE_F_MDS and H_F_MDS are all valid; a missing column counts as
    invalid (e.g. G_F_MDS with check_ground_heat_flux=False)."""
    cols = ("NETRAD", "G_F_MDS", "LE_F_MDS", "H_F_MDS")
    return np.logical_and.reduce([np.isfinite(ec_df[c].to_numpy(float)) if c in ec_df
                                  else np.zeros(len(ec_df), dtype=bool) for c in cols])


def read_hourly_table(ec_filename,
                      use_radiation_components=False,
                      check_ground_heat_flux=True):

    ec_df = pd.read_csv(ec_filename, sep=',', na_values=-9999)
    columns = list(ec_df.columns)
    if len(ec_df) == 0:
        logger.critical(f"No valid FLUXNET data, skipping site")
        return None

    if "NETRAD" not in columns:
        logger.info(f"NETRAD field missing, checking for radiation components")
        use_radiation_components=True

    if use_radiation_components:
        if "LW_OUT" not in columns or "SW_OUT" not in columns \
                or "SW_IN_F" not in columns or "LW_IN_F" not in columns:
            logger.warning(f"No FLUXNET net radiation components")
            ec_df["NETRAD"] = np.nan
        else:
            ec_df["NETRAD"] = ec_df["SW_IN_F"] + ec_df["LW_IN_F"] \
                          - (ec_df["SW_OUT"] + ec_df["LW_OUT"])

    if check_ground_heat_flux:
        if "G_F_MDS" not in columns:
            logger.warning(f"No FLUXNET ground heat flux available,")
            ec_df["G_F_MDS"] = np.nan

    # Convert to Kelvin and mb
    ec_df.loc[:, "TA_F"] = ec_df["TA_F"].values + 273.15
    ec_df.loc[:, "PA_F"] = ec_df["PA_F"].values * 10

    new_cols = {}
    new_cols["EA_F"] = met.calc_vapor_pressure(
        ec_df["TA_F"].values) - ec_df["VPD_F"].values

    ec_df["TIMESTAMP_START"] = pd.to_datetime(ec_df["TIMESTAMP_START"],
                                              format="%Y%m%d%H%M")
    ec_df["TIMESTAMP_END"] = pd.to_datetime(ec_df["TIMESTAMP_END"],
                                            format="%Y%m%d%H%M")

    new_cols["TIMESTAMP"] = pd.to_datetime(
        ec_df[["TIMESTAMP_START", "TIMESTAMP_END"]].mean(axis=1))

    new_cols["DATE"] = new_cols["TIMESTAMP"].dt.date
    new_cols["ALL_EB"] = _all_energy_balance(ec_df)

    ec_df = pd.concat([ec_df, pd.DataFrame(new_cols)], axis=1)

    return ec_df


def read_daily_table(ec_filename,
                     use_radiation_components=False,
                     check_ground_heat_flux=True):
    ec_df = pd.read_csv(ec_filename, sep=',', na_values=-9999)
    columns = list(ec_df.columns)
    if len(ec_df) == 0:
        logger.warning(f"No valid FLUXNET data, skipping site")
        return None

    if "NETRAD" not in columns:
        logger.info(f"NETRAD field missing, checking for radiation components")
        use_radiation_components=True

    if use_radiation_components:
        if "LW_OUT" not in columns or "SW_OUT" not in columns \
                or "SW_IN_F" not in columns or "LW_IN_F" not in columns:
            logger.warning(f"No FLUXNET net radiation components")
            ec_df["NETRAD"] = np.nan
        else:
            ec_df["NETRAD"] = ec_df["SW_IN_F"] + ec_df["LW_IN_F"] \
                              - (ec_df["SW_OUT"] + ec_df["LW_OUT"])

    if check_ground_heat_flux:
        if "G_F_MDS" not in columns:
            logger.warning(f"No FLUXNET ground heat flux available")
            ec_df["G_F_MDS"] = np.nan


    # Convert to Kelvin and mb
    ec_df.loc[:, "TA_F"] = ec_df["TA_F"].values + 273.15
    ec_df.loc[:, "PA_F"] = ec_df["PA_F"].values * 10

    new_cols = {}
    new_cols["EA_F"] = met.calc_vapor_pressure(
        ec_df["TA_F"].values) - ec_df["VPD_F"].values
    ec_df["TIMESTAMP"] = pd.to_datetime(ec_df["TIMESTAMP"],
                                        format="%Y%m%d")

    new_cols["DATE"] = ec_df["TIMESTAMP"].dt.date
    new_cols["ALL_EB"] = _all_energy_balance(ec_df)

    ec_df = pd.concat([ec_df, pd.DataFrame(new_cols)], axis=1)

    return ec_df


def swc_daily_table(ec_daily_filename,
                    use_radiation_components=False,
                    check_ground_heat_flux=True):

    ec_df = read_daily_table(
        ec_daily_filename,
        use_radiation_components=use_radiation_components,
        check_ground_heat_flux=check_ground_heat_flux)

    swc_fields = [i for i in ec_df.columns
                  if "SWC_F_MDS_" in i and "QC" not in i]
    new_cols = {}
    if len(swc_fields) >= 1:
        new_cols["SWC"] = np.nanmean(ec_df[swc_fields], axis=1)
        new_cols["SMDI"] = di.calc_smdi(new_cols["SWC"])

    else:
        new_cols["SWC"] = np.full(len(ec_df), np.nan)
        new_cols["SMDI"] = np.full(len(ec_df), np.nan)

    ec_df = pd.concat([ec_df, pd.DataFrame(new_cols)], axis=1)
    ec_df = ec_df[["DATE", "SWC", "SMDI"]]
    return ec_df


def et_daily_table(ec_daily_filename,
                   use_radiation_components=False,
                   check_ground_heat_flux=True,
                   include_ef_correction=False):

    # ET estimates (members of the ensemble) ...
    ET_VARS = ["ET_F_MDS", "ET_RES", "ET_BR", "ET_CORR"]
    # ... and ET uncertainties, which are not ensemble members
    ET_UNC_VARS = ["ET_CORR_JOINTUNC", "ET_RANDUNC"]
    ET_DERIVED = ["ET_ENS", "ET_ENS_UNC", "ET_MIN", "ET_MAX", "ET_RECTUNC"]

    ec_df = read_daily_table(
        ec_daily_filename,
        use_radiation_components=use_radiation_components,
        check_ground_heat_flux=check_ground_heat_flux)

    if "NETRAD" not in ec_df.columns or "G_F_MDS" not in ec_df.columns:
        logger.critical("Energy Balance Closure not possible to compute")
        ec_df = ec_df.copy()
        for var in ET_VARS + ET_UNC_VARS + ET_DERIVED:
            ec_df[var] = np.nan
        if include_ef_correction:
            ec_df["ET_EF"] = np.nan
        out_vars = ["DATE", "ALL_EB"] + ET_VARS \
            + (["ET_EF"] if include_ef_correction else []) \
            + ET_UNC_VARS + ET_DERIVED
        return ec_df[out_vars]

    ec_df = ebc.ebc(ec_df, include_ef_correction=include_ef_correction)

    new_cols = {}
    for et_var, le_var in (("ET_F_MDS", "LE_F_MDS"), ("ET_RES", "LE_RES"),
                           ("ET_BR", "LE_BR"), ("ET_ENS", "LE_ENS"),
                           ("ET_CORR", "LE_CORR"),
                           ("ET_CORR_JOINTUNC", "LE_CORR_JOINTUNC"),
                           ("ET_RANDUNC", "LE_RANDUNC")):
        new_cols[et_var] = met.flux_2_evaporation(
            ec_df[le_var], ec_df["TA_F"], time_domain=24)

    if include_ef_correction:
        new_cols["ET_EF"] = met.flux_2_evaporation(
            ec_df["LE_EF"], ec_df["TA_F"], time_domain=24)
        ET_VARS.append("ET_EF")

    ec_df = pd.concat([ec_df, pd.DataFrame(new_cols)], axis=1)
    new_cols = {}
    new_cols["ET_MIN"] = np.nanmin(ec_df[["ET_F_MDS", "ET_RES"]], axis=1)
    new_cols["ET_MAX"] = np.nanmax(ec_df[["ET_F_MDS", "ET_RES"]], axis=1)
    new_cols["ET_ENS_UNC"] = np.nanstd(ec_df[ET_VARS], axis=1)
    new_cols["ET_RECTUNC"] = 0.5 * np.abs(new_cols["ET_MAX"]
                                          - new_cols["ET_MIN"]) \
        / np.sqrt(3)

    ec_df = pd.concat([ec_df, pd.DataFrame(new_cols)], axis=1)
    out_vars = ["DATE", "ALL_EB"] + ET_VARS + ET_UNC_VARS + ET_DERIVED
    return ec_df[out_vars]