import numpy as np
import pandas as pd


def ebc(df):
    ef_dd = mean_evaporative_fraction(df, days_offset=3)
    closure_error = df['NETRAD'] - (df['G_F_MDS']
                                    + df['H_F_MDS'] + df['LE_F_MDS'])

    # We olly know the upper and lower limits of uncertainty.
    # We assume the value is equally likely to fall anywhere in between,
    # i.e. a rectangular or uniform distribution.
    # The standard uncertainty for a rectangular distribution is then
    unc = 0.5 * np.abs(closure_error) / np.sqrt(3)
    df["LE_RES"] = df['NETRAD'] - df['G_F_MDS'] - df['H_F_MDS']
    df["H_RES"] = df['NETRAD'] - df['G_F_MDS'] - df['LE_F_MDS']
    [df["LE_BR"], df["H_BR"]] = bowen_ratio_closure(df["NETRAD"],
                                                    df["G_F_MDS"],
                                                    df["H_F_MDS"],
                                                    df["LE_F_MDS"])

    df["LE_EF"] = df['LE_F_MDS'] + closure_error * ef_dd
    df["H_EF"] = df['LE_F_MDS'] + closure_error * (1 - ef_dd)
    df["LE_ENS"] = np.nanmean(
        df[["LE_RES",  # Residual correction to LE
            "LE_BR",  # Instantaneous Bowen-Ratio correction to LE & H
            "LE_F_MDS",  # Residual correction to H
            "LE_EF",  # Average Energy-Fraction correction to LE & H
            "LE_CORR"  # FLUXNET2015 BR correction to LE & H
          ]],
        axis=1)

    df["H_ENS"] = df['NETRAD'] - df['G_F_MDS'] - df['LE_ENS']
    df["LE_UNC_RECT"] = unc
    df["H_UNC_RECT"] = unc
    df["LE_UNC_ENS"] = np.nanstd(
        df[["LE_RES",  # Residual correction to LE
            "LE_BR",  # Instantaneous Bowen-Ratio correction to LE & H
            "LE_F_MDS",  # Residual correction to H
            "LE_EF",  # Average Energy-Fraction correction to LE & H
            "LE_CORR"  # FLUXNET2015 BR correction to LE & H
            ]],
        axis=1)

    df["H_UNC_ENS"] = np.nanstd(
        df[["H_RES",  # Residual correction to LE
            "H_BR",  # Instantaneous Bowen-Ratio correction to LE & H
            "H_F_MDS",  # Residual correction to H
            "H_EF",  # Average Energy-Fraction correction to LE & H
            "H_CORR"  # FLUXNET2015 BR correction to LE & H
            ]],
        axis=1)

    df["LE_MIN"] = np.nanmin(df[["LE_RES", "LE_F_MDS"]], axis=1)
    df["LE_MAX"] = np.nanmax(df[["LE_RES", "LE_F_MDS"]], axis=1)
    df["H_MIN"] = np.nanmin(df[["H_RES", "H_F_MDS"]], axis=1)
    df["H_MAX"] = np.nanmax(df[["H_RES", "H_F_MDS"]], axis=1)

    return df


def bowen_ratio_closure(rn, g, h, le, br_range_exclude=[-1.3, -0.7]):
    br = h / le
    le_br = le.copy()
    h_br = h.copy()
    valid_br = np.logical_or(br <= br_range_exclude[0],
                             br >= br_range_exclude[1])

    le_br[valid_br] = (rn[valid_br] - g[valid_br]) / (1 + br[valid_br])
    h_br[valid_br] = rn[valid_br] - g[valid_br] - le_br[valid_br]
    return le_br, h_br



def mean_evaporative_fraction(df, days_offset=3):
    ef_dd = np.full_like(df["LE_F_MDS"], np.nan)
    for date in np.unique(df["DATE"]):
        day = df["DATE"] == date
        date_ini = date - pd.to_timedelta(days_offset, "D")
        date_end = date + pd.to_timedelta(days_offset, "D")
        dates = np.logical_and(df["DATE"] >= date_ini, df["DATE"] <= date_end)
        mean_le = np.nanmean(df.loc[dates, "LE_F_MDS"])
        mean_h = np.nanmean(df.loc[dates, "H_F_MDS"])
        ef = mean_le / (mean_le + mean_h)
        ef_dd[day] = np.clip(ef, 0 , 1)

    return ef_dd