import numpy as np
import pandas as pd
from scipy.stats import fisk, norm
from scipy.special import gamma
from scipy.optimize import minimize_scalar
import datetime as dt
import matplotlib.pyplot as plt
import logging
logger = logging.getLogger(__name__)

WET_LIMIT = 0.5
NORMAL_LIMIT = (0.5, -0.5)
MILD_DROUGHT_LIMIT = (-0.5, -1.5)
SEVERE_DROUGTH_LIMIT = -1.5
WET = -1
NORMAL = 0
MILD = 1
SEVERE = 2


def calc_smdi(sm_arr):
    """
    Computes the Soil Moisture Drought Index

    Parameters
    ----------
    sm_arr : array_like
        Soil moisture input array (0-1)

    Returns
    -------
    smdi : array_like
        Soil Moisture Drought Index

    References
    ----------
    .. [Li2025] Li, F., Q. Xin, C. Yi, et al. 2025.
        Limited Regulation of Canopy Water Use Efficiency by
        Stomatal Behavior Under Drought Propagation.
        Global Change Biology 31, no. 7: e70381.
        https://doi.org/10.1111/gcb.70381
    """
    sm_med = np.nanmedian(sm_arr)
    sm_max = np.nanmax(sm_arr)
    sm_min = np.nanmin(sm_arr)
    smd = np.full_like(sm_arr, np.nan)
    case = sm_arr <= sm_med
    smd[case] = (sm_arr[case] - sm_med) / (sm_med - sm_min)
    smd[~case] = (sm_arr[~case] - sm_med) / (sm_max - sm_med)
    smdi = []
    first = True
    for i in range(np.size(sm_arr)):
        if first:
            if np.isfinite(smd[i]):
                smdi.append(4 * smd[i])
                first = False
            else:
                smdi.append(np.nan)
        else:
            if np.isfinite(smd[i]):
                smdi.append(0.5 * smdi[-1] + 2 * smd[i])
            else:
                smdi.append(smdi[-1])

    smdi = np.asarray(smdi)
    return smdi


def calc_spei(date,
              rain,
              et,
              time_scale_days=30,
              min_periods=None,
              plot_fit=None):
    """
    Computes the Standardized Precipitation-Evaporation Index

    Parameters
    ----------
    date : list or array_like
        list of datetime objects
    rain : list or array_like
        Observed rainfall (mm)
    et : list or array_like
        Reference ET (mm)
    time_scale_days : int
        SPEI scale in days

    Returns
    -------
    df : DataFrame
        SPEI dataframe for the given temporal scale

    References
    ----------
    .. [Begueria2014] Beguería, S., Vicente-Serrano, S.M., Fergus Reig,
        Borja Latorre.
        Standardized Precipitation Evapotranspiration Index (SPEI)
        revisited (2014): parameter fitting, evapotranspiration models,
        kernel weighting, tools, datasets and drought monitoring.
        International Journal of Climatology, 34: 3001-3023
        https://doi.org/10.1002/joc.3887
    """
    if isinstance(min_periods, type(None)):
        min_periods = time_scale_days
    df = pd.DataFrame({"DATE": date, "ET": et, "P": rain})
    df.loc[:, "DATE"] = pd.to_datetime(df["DATE"])
    df = df.rolling(dt.timedelta(days=time_scale_days),
                    on="DATE",
                    min_periods=min_periods).sum()
    df["D"] = df["P"] - df["ET"]
    df = df.dropna()
    df["SPEI"] = si_fisk(df["D"].values, plot_fit=plot_fit)
    return df[["DATE", "SPEI"]]


def si_fisk(ts, plot_fit=None):
    """
    Computes the standardized values based on a LogLogistic (Fisk)
    distribution

    Parameters
    ----------
    ts : array_like
        Input timeseries

    Returns
    -------
    si : array_like
        Output standardized timeseries
    """

    valid = np.isfinite(ts)
    if np.any(valid):
        loc_0, scale_0, shape_0 = unbiased_pwm(ts[valid])
        c, loc, scale = fisk.fit(ts[valid],
                                 shape_0, scale=scale_0, loc=loc_0)
        rv = fisk(c, loc=loc, scale=scale)
        si = norm.ppf(rv.cdf(ts))
        if plot_fit:
            plt.hist(ts, bins="auto", density=True,
                     histtype='stepfilled', alpha=0.2,
                     label="Histogram")

            x = np.linspace(rv.ppf(0.01), rv.ppf(0.99), 100)
            plt.plot(x, rv.pdf(x),
                     'r-', lw=5, alpha=0.6, label='Fisk pdf')
            plt.legend()
            plt.savefig(plot_fit)
            plt.close()

    else:
        si = np.full_like(ts, np.nan)
    return si


def unbiased_pwm(ts):
    def calculate_pwms(data):
        """Calculate unbiased PWMs"""
        data = np.sort(data)
        n = len(data)
        i = np.arange(n)
        # Weights for b1 and b2
        w1 = i / (n - 1)
        w2 = i * (i - 1) / ((n - 1) * (n - 2))
        b0 = np.mean(data)
        b1 = np.sum(w1 * data) / n
        b2 = np.sum(w2 * data) / n

        return b0, b1, b2

    def theoretical_tau3(kappa):
        g1 = gamma(1 + 1 / kappa)
        g2 = gamma(1 + 2 / kappa)
        g3 = gamma(1 + 3 / kappa)
        numerator = g3 - 3 * g2 * g1 + 2 * g1 ** 3
        denominator = g2 - g1 ** 2
        return numerator / denominator

    def _objective_kappa(kappa, tau3):
        try:
            return theoretical_tau3(kappa) - tau3
        except:
            return np.inf

    # Calculate PWMs
    b0, b1, b2 = calculate_pwms(ts)
    # Convert PWMs to L-moments
    l1 = b0.copy()
    l2 = 2 * b1 - b0
    l3 = 6 * b2 - 6 * b1 + b0
    # Compute L-moment ratios
    tau = l2 / l1  # L-CV
    tau3 = l3 / l2  # L-skewness
    res = minimize_scalar(_objective_kappa,
                          bounds=(0, 100), args=(tau3))

    shape = res.x
    # Estimate scale parameter alpha
    scale = l2 / (gamma(1 + 1 / shape) * (1 - 2**(-1 / shape)))
    # Estimate location parameter xi
    loc = l1 - scale * gamma(1 + 1 / shape)

    return loc, scale, shape


def set_drought_phases(sdi):
    """

    Parameters
    ----------
    sdi : array_like
        Standardized Drought Index

    Returns
    -------
    sdi_class : array_like
        Drought classification based on sdi ranges:
        wet conditions -> -1
        normal conditions -> 0
        mild drought -> 1
        severe drought -> 2

    References
    ----------
    .. [Li2025] Li, F., Q. Xin, C. Yi, et al. 2025.
        Limited Regulation of Canopy Water Use Efficiency by
        Stomatal Behavior Under Drought Propagation.
        Global Change Biology 31, no. 7: e70381.
        https://doi.org/10.1111/gcb.70381
    """

    sdi_class = np.full_like(sdi, WET, dtype=np.byte)
    # Find normal conditions
    valid = np.logical_and(sdi <= NORMAL_LIMIT[0], sdi > NORMAL_LIMIT[1])
    sdi_class[valid] = NORMAL
    # Find mild drought conditions
    valid = np.logical_and(sdi <= MILD_DROUGHT_LIMIT[0],
                           sdi > MILD_DROUGHT_LIMIT[1])

    sdi_class[valid] = MILD
    # Find mild drought conditions
    valid = sdi <= SEVERE_DROUGTH_LIMIT
    sdi_class[valid] = SEVERE
    return sdi_class


def drought_propagation_framework(spei, sdmi, min_duration=14):
    """

    Parameters
    ----------
    spei : array_like
        Standardized Precipitation-Evaporation Index
    sdmi : array_like
        Standardized Drought Moisture Index
    min_duration : int
        Expected minimum duration for each phase, default=14 days

    Returns
    -------
    drought_phase : array_like
        Drought classification based on sdi ranges:
        wet conditions -> -1
        normal conditions -> 0
        mild drought -> 1
        severe drought -> 2

    References
    ----------
    .. [Li2025] Li, F., Q. Xin, C. Yi, et al. 2025.
        Limited Regulation of Canopy Water Use Efficiency by
        Stomatal Behavior Under Drought Propagation.
        Global Change Biology 31, no. 7: e70381.
        https://doi.org/10.1111/gcb.70381
    """

    def merge_phases(phases, min_duration):
        df = pd.DataFrame(phases, columns=["phase"])
        while True:
            df['phase_change'] = (df['phase'] != df['phase'].shift()).cumsum()
            length_df = df.groupby(
                ['phase', 'phase_change']).size().reset_index(name='length')
            length_df = length_df.loc[length_df["length"] < min_duration]
            last_phase = df['phase_change'].max()
            if len(length_df) > 0:
                for id, row in length_df.iterrows():
                    phase_change = row["phase_change"]
                    if phase_change == 1:
                        prev = df["phase_change"] == phase_change + 1
                    else:
                        prev = df["phase_change"] == phase_change - 1
                    if np.any(prev):
                        prev_phase = df.loc[prev, "phase"].iloc[0]
                    else:
                        prev_phase = max(row["phase"] - 1, 0)
                    if phase_change == last_phase:
                        next = df["phase_change"] == phase_change - 1
                    else:
                        next = df["phase_change"] == phase_change + 1
                    if np.any(next):
                        next_phase = df.loc[next, "phase"].iloc[0]
                    else:
                        next_phase = min(row["phase"] + 1, 8)
                    case = df["phase_change"] == phase_change
                    if row["phase"] <= 5:
                        df.loc[case, "phase"] = prev_phase
                    elif row["phase"] < 0 or row["phase"] >= 8:
                        df.loc[case, "phase"] = 0
                    else:
                        df.loc[case, "phase"] = next_phase
            else:
                break

        return df["phase"].values


    spei_class = set_drought_phases(spei)
    sdmi_class = set_drought_phases(sdmi)
    drought_phase = np.full_like(spei_class, np.nan, dtype=float)
    case = np.logical_or(spei_class == WET, sdmi_class == WET)
    drought_phase[case] = 0
    case = np.logical_and(spei_class == NORMAL, sdmi_class == NORMAL)
    drought_phase[case] = 1
    case = np.logical_and(spei_class == MILD, sdmi_class == NORMAL)
    drought_phase[case] = 2
    case = np.logical_and(spei_class == MILD, sdmi_class == MILD)
    drought_phase[case] = 3
    case = np.logical_and(spei_class == SEVERE, sdmi_class == MILD)
    drought_phase[case] = 4
    case = np.logical_and(spei_class == SEVERE, sdmi_class == SEVERE)
    drought_phase[case] = 5
    case = np.logical_and(spei_class == MILD, sdmi_class == SEVERE)
    drought_phase[case] = 6
    case = np.logical_and(spei_class == NORMAL, sdmi_class == MILD)
    drought_phase[case] = 8
    # Fill the remaining cases with the previous phase
    drought_phase = pd.Series(drought_phase).ffill().bfill().values
    logger.info("Separate phase 3 from 7 based on the timeseries development")
    df = pd.DataFrame(drought_phase, columns=["phase"])
    while True:
        # Find cases where phase 3 is preceded by a larger phase
        diff = (df['phase'] - df['phase'].shift())
        case = np.logical_and(drought_phase == 3, diff < 0)
        if np.sum(case) > 0:
            drought_phase[case] = 7
        else:
            break

    logger.info(f"Eliminate phases with less than {min_duration} consecutive days")
    drought_phase = merge_phases(drought_phase, min_duration)
    return drought_phase

