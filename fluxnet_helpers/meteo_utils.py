import numpy as np

EPSILON = 0.622
# gas constant for dry air, J/(kg*degK)
R_D = 287.04
# acceleration of gravity (m s-2)
GRAVITY = 9.8
# von Karman's constant
KARMAN = 0.41

def calc_vapor_pressure(t_k):
    """Calculate the saturation water vapour pressure.

    Parameters
    ----------
    t_k : array_like
        temperature (K).

    Returns
    -------
    ea : array_like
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
    flux : array_like
        heat flux value to be converted,
        usually refers to latent heat flux LE to be converted to ET
    T_K : array_like
        environmental temperature in Kelvin. Default=20 Celsius
    time_domain : float
        Temporal window in hours. Default 1 hour (mm h-1)

    Returns
    -------
    et : array_like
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
    t_a_k : array_like
        Air temperature (Kelvin).

    Returns
    -------
    Lambda : array_like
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
    c_p : array_like
        heat capacity of (moist) air at constant pressure (J kg-1 K-1).
    p : array_like
        atmopheric pressure (mb).
    lambda_ : array_like
        latent heat of vaporzation (J kg-1).

    Returns
    -------
    psicr : array_like
        Psicrometric constant (mb C-1)."""

    psicr = c_p * p / (EPSILON * lambda_)
    return psicr


def calc_rho(p, ea, t_a_k):
    """Calculates the density of air.

    Parameters
    ----------
    p : array_like
        total air pressure (dry air + water vapour) (mb).
    ea : array_like
        water vapor pressure at reference height above canopy (mb).
    t_a_k : array_like
        air temperature at reference height (Kelvin).

    Returns
    -------
    rho : array_like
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
    density of air-free water at a pressure of 101.325kPa

    Parameters
    ----------
    t_k : array_like
        air temperature at reference height (Kelvin).
    Returns
    -------
    rho_w : array_like
        density of water (kg m-3)
    """

    t = t_k - 273.15  # Temperature in Celsius
    rho_w = (999.83952 + 16.945176 * t - 7.9870401e-3 * t**2
             - 46.170461e-6 * t**3 + 105.56302e-9 * t**4
             - 280.54253e-12 * t**5) / (1 + 16.897850e-3 * t)

    return rho_w


def calc_mo_length(ustar, t_a_k, rho, c_p, h, le):
    '''Calculates the Monin-Obukhov length.

    Parameters
    ----------
    ustar : float
        friction velocity (m s-1).
    t_a_k : float
        air temperature (Kelvin).
    rho : float
        air density (kg m-3).
    c_p : float
        Heat capacity of air at constant pressure (J kg-1 K-1).
    h : float
        sensible heat flux (W m-2).
    le : float
        latent heat flux (W m-2).

    Returns
    -------
    L : float
        Obukhov stability length (m).

    References
    ----------
    .. [Brutsaert2005] Brutsaert, W. (2005).
        Hydrology: an introduction (Vol. 61, No. 8).
        Cambridge: Cambridge University Press.'''

    # Convert input scalars to numpy arrays
    ustar, t_a_k, rho, c_p, h, le = map(
        np.asarray, (ustar, t_a_k, rho, c_p, h, le))
    # convert latent heat into rate of surface evaporation (kg m-2 s-1)
    lambda_ = calc_lambda(t_a_k)  # in J kg-1
    evap = le / lambda_
    # Virtual sensible heat flux
    h_v = h + (0.61 * t_a_k * c_p * evap)
    l_mo = np.full_like(ustar, np.inf)
    i = h_v != 0
    l_const = np.asarray(KARMAN * GRAVITY / t_a_k)
    l_mo[i] = -ustar[i]**3 / (l_const[i] * (h_v[i] / (rho[i] * c_p[i])))
    return l_mo

