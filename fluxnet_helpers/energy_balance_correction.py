import numpy as np
import pandas as pd
import datetime as dt


def ebc(df, include_ef_correction=False):
    LE_VARS = ["LE_RES",  # Residual correction to LE
               "LE_BR",  # Instantaneous Bowen-Ratio correction to LE & H
               "LE_F_MDS",  # Residual correction to H
               "LE_CORR"  # FLUXNET2015 EBR correction to LE & H
              ]

    H_VARS = ["H_RES",  # Residual correction to LE
              "H_BR",  # Instantaneous Bowen-Ratio correction to LE & H
              "H_F_MDS",  # Residual correction to H
              "H_CORR"  # FLUXNET2015 EBR correction to LE & H
              ]

    closure_error = df['NETRAD'] - (df['G_F_MDS']
                                    + df['H_F_MDS'] + df['LE_F_MDS'])

    # We olly know the upper and lower limits of uncertainty.
    # We assume the value is equally likely to fall anywhere in between,
    # i.e. a rectangular or uniform distribution.
    # The standard uncertainty for a rectangular distribution is then
    unc = 0.5 * np.abs(closure_error) / np.sqrt(3)
    new_cols = {}
    new_cols["LE_RES"] = df['NETRAD'] - df['G_F_MDS'] - df['H_F_MDS']
    new_cols["H_RES"] = df['NETRAD'] - df['G_F_MDS'] - df['LE_F_MDS']
    [new_cols["LE_BR"], new_cols["H_BR"]] = bowen_ratio_closure(
        df["NETRAD"], df["G_F_MDS"], df["H_F_MDS"], df["LE_F_MDS"])

    if include_ef_correction:
        # Average Energy-Fraction correction to LE & H
        ef_dd = mean_evaporative_fraction(df)
        new_cols["LE_EF"] = df['LE_F_MDS'] + closure_error * ef_dd
        new_cols["H_EF"] = df['LE_F_MDS'] + closure_error * (1 - ef_dd)
        LE_VARS.append("LE_EF")
        H_VARS.append("H_EF")

    df = pd.concat([df, pd.DataFrame(new_cols)], axis=1)
    new_cols = {}
    new_cols["LE_ENS"] = np.nanmean(df[LE_VARS], axis=1)
    new_cols["H_ENS"] = np.nanmean(df[H_VARS], axis=1)
    new_cols["LE_RECTUNC"] = unc
    new_cols["H_RECTUNC"] = unc
    new_cols["LE_ENS_UNC"] = np.nanstd(df[LE_VARS], axis=1)
    new_cols["H_ENS_UNC"] = np.nanstd(df[H_VARS], axis=1)
    new_cols["LE_MIN"] = np.nanmin(df[["LE_RES", "LE_F_MDS"]], axis=1)
    new_cols["LE_MAX"] = np.nanmax(df[["LE_RES", "LE_F_MDS"]], axis=1)
    new_cols["H_MIN"] = np.nanmin(df[["H_RES", "H_F_MDS"]], axis=1)
    new_cols["H_MAX"] = np.nanmax(df[["H_RES", "H_F_MDS"]], axis=1)
    df = pd.concat([df, pd.DataFrame(new_cols)], axis=1)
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



def mean_evaporative_fraction(df, days_length=7):

    """

    Parameters
    ----------
    df : Pandas DataFrame
        Input FLUXNET dataframe
    days_length : int
        Moving window size in days

    Returns
    -------

    References
    ----------
    .. [Liu2019] Liu, X., Xu, J., Yang, S., & Lv, Y. (2019).
        Surface Energy Partitioning and Evaporative Fraction in a Water-Saving
        Irrigated Rice Field.
        Atmosphere, 10(2), 51.
        https://doi.org/10.3390/atmos10020051
    """
    df = df[["DATE", "LE_F_MDS", "H_F_MDS"]]
    df["DATE"] = pd.to_datetime(df["DATE"])
    df_daily = df.groupby("DATE").aggregate(np.nanmean)
    df_daily = df_daily.rolling(dt.timedelta(days=days_length),
                                center=True).aggregate(np.nanmean)

    df_daily["EF"] = np.clip(
        df_daily["LE_F_MDS"] / (df_daily["LE_F_MDS"] + df_daily["H_F_MDS"]),
        0, 1)
    df = df.merge(df_daily, left_on="DATE", right_index=True,
                  suffixes=["", "_DD"])
    ef_dd = df["EF"].values
    return ef_dd



