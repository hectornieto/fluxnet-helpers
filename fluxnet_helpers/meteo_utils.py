import numpy as np
import pandas as pd
from scipy.stats import fisk, norm
from scipy.special import gamma
from scipy.optimize import brentq, minimize_scalar
import datetime as dt
import matplotlib.pyplot as plt

EPSILON = 0.622
# gas constant for dry air, J/(kg*degK)
R_D = 287.04
# acceleration of gravity (m s-2)
GRAVITY = 9.8


def calc_vapor_pressure(t_k):
    """Calculate the saturation water vapour pressure.

    Parameters
    ----------
    t_k : float
        temperature (K).

    Returns
    -------
    ea : float
        saturation water vapour pressure (mb).
    """

    t_c = t_k - 273.15
    ea = 6.112 * np.exp((17.67 * t_c) / (t_c + 243.5))
    return ea


def flux_2_evaporation(flux, t_k=20 + 273.15, time_domain=1):
    """Converts heat flux units (W m-2) to evaporation rates (mm time-1)
    to a given temporal window

    Parameters
    ----------
    flux : float or numpy array
        heat flux value to be converted,
        usually refers to latent heat flux LE to be converted to ET
    T_K : float or numpy array
        environmental temperature in Kelvin. Default=20 Celsius
    time_domain : float
        Temporal window in hours. Default 1 hour (mm h-1)

    Returns
    -------
    et : float or numpy array
        evaporation rate at the time_domain. Default mm h-1
    """
    # Calculate latent heat of vaporization
    lambda_ = calc_lambda(t_k)  # J kg-1
    # Density of water
    rho_w = calc_rho_w(t_k)  # kg m-3
    et = flux / (rho_w * lambda_)  # m s-1
    # Convert instantaneous rate to the time_domain rate
    et = et * 1e3 * time_domain * 3600.  # mm
    return et


def calc_lambda(t_a_k):
    """Calculates the latent heat of vaporization.

    Parameters
    ----------
    t_a_k : float
        Air temperature (Kelvin).

    Returns
    -------
    Lambda : float
        Latent heat of vaporisation (J kg-1).

    References
    ----------
    based on Eq. 3-1 Allen FAO98 """

    lambda_ = 1e6 * (2.501 - (2.361e-3 * (t_a_k - 273.15)))
    return lambda_




def calc_psicr(c_p, p, lambda_):
    """ Calculates the psicrometric constant.

    Parameters
    ----------
    c_p : float
        heat capacity of (moist) air at constant pressure (J kg-1 K-1).
    p : float
        atmopheric pressure (mb).
    lambda_ : float
        latent heat of vaporzation (J kg-1).

    Returns
    -------
    psicr : float
        Psicrometric constant (mb C-1)."""

    psicr = c_p * p / (EPSILON * lambda_)
    return psicr


def calc_rho(p, ea, t_a_k):
    """Calculates the density of air.

    Parameters
    ----------
    p : float
        total air pressure (dry air + water vapour) (mb).
    ea : float
        water vapor pressure at reference height above canopy (mb).
    t_a_k : float
        air temperature at reference height (Kelvin).

    Returns
    -------
    rho : float
        density of air (kg m-3).

    References
    ----------
    based on equation (2.6) from Brutsaert (2005): Hydrology -
    An Introduction (pp 25)."""

    # p is multiplied by 100 to convert from mb to Pascals
    rho = ((p * 100.0) / (R_D * t_a_k)) * (1.0 - (1.0 - EPSILON) * ea / p)
    return rho


def calc_rho_w(t_k):
    """
    density of air-free water ata pressure of 101.325kPa
    :param T_K:
    :return:
    density of water (kg m-3)
    """
    t = t_k - 273.15  # Temperature in Celsius
    rho_w = (999.83952 + 16.945176 * t - 7.9870401e-3 * t**2
             - 46.170461e-6 * t**3 + 105.56302e-9 * t**4
             - 280.54253e-12 * t**5) / (1 + 16.897850e-3 * t)

    return rho_w


def calc_smdi(sm_arr):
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

    def objective_kappa(kappa, tau3):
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
    res = minimize_scalar(objective_kappa,
                            bounds=(0, 100), args=(tau3))
    shape = res.x
    # Estimate scale parameter alpha
    scale = l2 / (gamma(1 + 1 / shape) * (1 - 2**(-1 / shape)))
    # Estimate location parameter xi
    loc = l1 - scale * gamma(1 + 1 / shape)

    return loc, scale, shape


