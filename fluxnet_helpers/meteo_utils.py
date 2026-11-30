import numpy as np

EPSILON = 0.622
# specific heat of dry air and of water vapour at constant pressure (J kg-1 K-1)
C_PD = 1003.5
C_PV = 1865.0
# gas constant for dry air, J/(kg*degK)
R_D = 287.04
# acceleration of gravity (m s-2)
GRAVITY = 9.8
# von Karman's constant
KARMAN = 0.41
# universal gas constant (J mol-1 K-1)
R_GAS = 8.31451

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



def calc_c_p(p, ea):
    ''' Calculates the heat capacity of air at constant pressure.

    Parameters
    ----------
    p : float
        total air pressure (dry air + water vapour) (mb).
    ea : float
        water vapor pressure at reference height above canopy (mb).

    Returns
    -------
    c_p : heat capacity of (moist) air at constant pressure (J kg-1 K-1).

    References
    ----------
    based on equation (6.1) from Maarten Ambaum (2010):
    Thermal Physics of the Atmosphere (pp 109).'''

    # first calculate specific humidity, rearanged eq (5.22) from Maarten
    # Ambaum (2010), (pp 100)
    q = EPSILON * ea / (p + (EPSILON - 1.0) * ea)
    # then the heat capacity of (moist) air
    c_p = (1.0 - q) * C_PD + q * C_PV
    return np.asarray(c_p)


def calc_delta_vapor_pressure(t_a_k):
    """Calculate the slope of saturation water vapour pressure.

    Parameters
    ----------
    t_a_k : float
        temperature (K).

    Returns
    -------
    s : float
        slope of the saturation water vapour pressure (kPa K-1)
    """

    t_c = t_a_k - 273.15
    s = 4098.0 * (0.6108 * np.exp(17.27 * t_c / (t_c + 237.3))) / ((t_c + 237.3)**2)
    return np.asarray(s)



def mol_to_ms(g_mol, ta, pa):
    """
    mol_to_ms(G_mol, TA, PA)

    Convert a conductance in mol m-2 s-1 to m s-1.

    G_ms  = G_mol * (Rgas * TA) / (PA)

    Parameters
    ----------
    g_mol : list or list like
        Conductance (mol m-2 s-1)
    ta : list or list like
        Air temperature (K)
    pa : list or list like
        Atmospheric pressure (hPa)

    Returns
    -------
    g_ms : list or list like
        Conductance (m s-1)
    """
    pa = pa * 100  # To Pascal
    g_ms = g_mol * (R_GAS * ta) / pa
    return g_ms
