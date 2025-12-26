import numpy as np
import pandas as pd
from . import meteo_utils as met
from . import enerby_balance_correction as ebc
from . import drought_indices as di


def read_hourly_table(ec_filename,
                      check_radiation_components=True,
                      check_ground_heat_flux=True):

    ec_df = pd.read_csv(ec_filename, sep=',', na_values=-9999)
    columns = list(ec_df.columns)
    if len(ec_df) == 0:
        print(f"No valid FLUXNET data, skipping site")
        return None

    if "NETRAD" not in columns:
        print(f"NETRAD field missing, checking for radiation components")
        check_radiation_components=True
    
    if check_radiation_components:
        if "LW_OUT" not in columns or "SW_OUT" not in columns \
                or "SW_IN_F" not in columns or "LW_IN_F" not in columns:
            print(f"No FLUXNET net radiation components, skipping site")
            return None

        ec_df["NETRAD"] = ec_df["SW_IN_F"] + ec_df["LW_IN_F"] \
                          - (ec_df["SW_OUT"] + ec_df["LW_OUT"])

    if check_ground_heat_flux:
        if "G_F_MDS" not in columns:
            print(f"No FLUXNET ground heat flux available, skipping site")
            return None


    # Convert to Kelvin and mb
    ec_df["TA_F"] += 273.15
    ec_df["PA_F"] *= 10

    ec_df["EA_F"] = met.calc_vapor_pressure(ec_df["TA_F"]) - ec_df["VPD_F"]
    ec_df["TIMESTAMP_START"] = pd.to_datetime(ec_df["TIMESTAMP_START"],
                                              format="%Y%m%d%H%M")
    ec_df["TIMESTAMP_END"] = pd.to_datetime(ec_df["TIMESTAMP_END"],
                                            format="%Y%m%d%H%M")
    ec_df["TIMESTAMP"] = pd.to_datetime(
        0.5 * ec_df["TIMESTAMP_START"].astype(int)
        + 0.5 * ec_df["TIMESTAMP_END"].astype(int))

    ec_df["DATE"] = ec_df["TIMESTAMP"].dt.date
    ec_df["ALL_EB"] = np.logical_and.reduce((np.isfinite(ec_df["NETRAD"]),
                                             np.isfinite(ec_df["G_F_MDS"]),
                                             np.isfinite(ec_df["LE_F_MDS"]),
                                             np.isfinite(ec_df["H_F_MDS"]),
                                             ))

    return ec_df


def read_daily_table(ec_filename,
                     check_radiation_components=False,
                     check_ground_heat_flux=True):
    ec_df = pd.read_csv(ec_filename, sep=',', na_values=-9999)
    columns = list(ec_df.columns)
    if len(ec_df) == 0:
        print(f"No valid FLUXNET data, skipping site")
        return None

    if "NETRAD" not in columns:
        print(f"NETRAD field missing, checking for radiation components")
        check_radiation_components=True

    if check_radiation_components:
        if "LW_OUT" not in columns or "SW_OUT" not in columns \
                or "SW_IN_F" not in columns or "LW_IN_F" not in columns:
            print(f"No FLUXNET net radiation components, skipping site")
            return None

        ec_df["NETRAD"] = ec_df["SW_IN_F"] + ec_df["LW_IN_F"] \
                          - (ec_df["SW_OUT"] + ec_df["LW_OUT"])

    if check_ground_heat_flux:
        if "G_F_MDS" not in columns:
            print(f"No FLUXNET ground heat flux available, skipping site")
            return None

    # Convert to Kelvin and mb
    ec_df["TA_F"] += 273.15
    ec_df["PA_F"] *= 10

    ec_df["EA_F"] = met.calc_vapor_pressure(ec_df["TA_F"]) - ec_df["VPD_F"]
    ec_df["TIMESTAMP"] = pd.to_datetime(ec_df["TIMESTAMP"],
                                              format="%Y%m%d")

    ec_df["DATE"] = ec_df["TIMESTAMP"].dt.date
    ec_df["ALL_EB"] = np.logical_and.reduce((np.isfinite(ec_df["NETRAD"]),
                                         np.isfinite(ec_df["G_F_MDS"]),
                                         np.isfinite(ec_df["LE_F_MDS"]),
                                         np.isfinite(ec_df["H_F_MDS"]),
                                         ))

    return ec_df


def swc_daily_table(ec_daily_filename,
                    check_radiation_components=False,
                    check_ground_heat_flux=True):

    ec_df = read_daily_table(
        ec_daily_filename,
        check_radiation_components=check_radiation_components,
        check_ground_heat_flux=check_ground_heat_flux)

    swc_fields = [i for i in ec_df.columns
                  if "SWC_F_MDS_" in i and "QC" not in i]

    if len(swc_fields) >= 1:
        ec_df["SWC"] = np.nanmean(ec_df[swc_fields], axis=1)
        ec_df["SMDI"] = di.calc_smdi(ec_df["SWC"].values)

    else:
        ec_df["SWC"] = np.nan
        ec_df["SMDI"] = np.nan

    ec_df = ec_df[["DATE", "SWC", "SMDI"]]
    return ec_df


def et_daily_table(ec_daily_filename,
                   check_radiation_components=False,
                   check_ground_heat_flux=True,
                   include_ef_correction=False):

    ET_VARS = ["ET_F_MDS", "ET_RES", "ET_BR", "ET_CORR", "ET_CORR_JOINTUNC"]
    ec_df = read_daily_table(
        ec_daily_filename,
        check_radiation_components=check_radiation_components,
        check_ground_heat_flux=check_ground_heat_flux)

    ec_df = ebc.ebc(ec_df, include_ef_correction=include_ef_correction)

    ec_df["ET_F_MDS"] = met.flux_2_evaporation(
        ec_df["LE_F_MDS"], ec_df["TA_F"], time_domain=24)

    ec_df["ET_RES"] = met.flux_2_evaporation(
        ec_df["LE_RES"], ec_df["TA_F"], time_domain=24)

    ec_df["ET_BR"] = met.flux_2_evaporation(
        ec_df["LE_BR"], ec_df["TA_F"], time_domain=24)

    ec_df["ET_ENS"] = met.flux_2_evaporation(
        ec_df["LE_ENS"], ec_df["TA_F"], time_domain=24)

    ec_df["ET_CORR"] = met.flux_2_evaporation(
        ec_df["LE_CORR"], ec_df["TA_F"], time_domain=24)

    ec_df["ET_CORR_JOINTUNC"] = met.flux_2_evaporation(
        ec_df["LE_CORR_JOINTUNC"], ec_df["TA_F"], time_domain=24)

    if include_ef_correction:
        ec_df["ET_EF"] = met.flux_2_evaporation(
            ec_df["LE_EF"], ec_df["TA_F"], time_domain=24)
        ET_VARS.append("ET_EF")

    ec_df["ET_MIN"] = np.nanmin(ec_df[ET_VARS], axis=1)
    ec_df["ET_MAX"] = np.nanmax(ec_df[ET_VARS], axis=1)
    ec_df["ET_ENS_UNC"] = np.nanstd(ec_df[ET_VARS], axis=1)
    ec_df["ET_RECTUNC"] = 0.5 * np.abs(ec_df["ET_MAX"]
                                        - ec_df["ET_MIN"]) \
                           / np.sqrt(3)

    ec_df["ET_CORR_JOINTUNC"] = met.flux_2_evaporation(
        ec_df["LE_CORR_JOINTUNC"], ec_df["TA_F"], time_domain=24)

    vars = ["DATE", "ALL_EB"] + ET_VARS + ["ET_ENS", "ET_ENS_UNC",
                                 "ET_MIN", "ET_MAX", "ET_RECTUNC",
                                 "ET_CORR_JOINTUNC"]
    ec_df = ec_df[vars]

    return ec_df

