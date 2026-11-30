import numpy as np
from model_evaluation import double_collocation as dc


def evaluate_ebc_fluxes(obs_min, obs_max, pre, sigma=0, p_list=(0.683, 0.95)):
    """
    Compute the EBC-aware validation metrics.

    The observation is the midpoint of [Raw flux, Residual correction] with
    a rectangular half-width
    a = |Residual correction - Raw flux| / 2 (variance a**2 / 3)
    plus the Gaussian sigma_rand. The combined standard uncertainty is
    u = sqrt(a**2 / 3 + sigma_rand**2) and z = (LE_mod - midpoint) / u.

    Parameters
    ----------
    obs_min : array_like
        Minimum values of observations
    obs_max : array_like
        Maximum values of observations
    pre : array_like
        Predicted values
    sigma : array_like
        Standard deviation of the Gaussian (random) term.
    p_list : sequence of float, default (0.683, 0.95)
        Coverage probabilities at which to evaluate the exact interval.

    Returns
    -------
    n: float
    share_var_EBC: float
    mean_z: float
    SD_z: float
    chi2_red: float
    r_rmse: float
    rmse_ora: float
    coverage: float
    frac_inside_bounds: float
    z: array_like
        Individual normalized error (pre - mid) / uncertainty
    """
    # Remove Na
    valid = np.logical_and.reduce((np.isfinite(obs_min),
                                   np.isfinite(obs_max),
                                   np.isfinite(pre),
                                   np.isfinite(sigma)))
    obs_min = obs_min[valid]
    obs_max = obs_max[valid]
    pre = pre[valid]
    sigma = sigma[valid]

    lo_b = np.minimum(obs_min, obs_max)
    hi_b = np.maximum(obs_min, obs_max)
    mid = 0.5 * (lo_b + hi_b)
    a = 0.5 * (hi_b - lo_b)
    u = np.sqrt(a**2 / 3.0 + sigma**2)  # combined standard unc.
    e = pre - mid
    z = e / u

    rmse_ref_removed = np.sqrt(max(np.mean(e**2 - u**2), 0.0))
    r_rmse = rmse_ref_removed / np.mean(mid)
    n =  int(len(z))
    share_var_EBC = np.mean((a**2 / 3) / u**2)
    mean_z = np.nanmean(z)
    SD_z = np.nanstd(z, ddof=1)
    chi2_red = np.nanmean((z**2))

    # coverage of the exact interval, plus the reference Gaussian coverage
    coverage = {}
    halfwidth = {}
    for p in p_list:
        h = dc.coverage_halfwidth(lo_b, hi_b, sigma=sigma, p=p)
        inside = (np.absolute(e) <= h)
        coverage[p] = np.nanmean(inside)
        halfwidth[p] = np.nanmean(h)

    # interval-distance error: zero if the model lies inside [raw, per_case] bounds
    dist = np.maximum.reduce([np.zeros(len(z)), lo_b - pre,
                              pre - hi_b])
    rmse_ora = float(np.sqrt(np.mean(dist**2)))
    frac_inside_bounds = float(np.mean(dist == 0))
    return (n, share_var_EBC, mean_z, SD_z, chi2_red, r_rmse,
            rmse_ora, coverage, frac_inside_bounds, z)


def joint_fluxes_distance(obs_h,
                          obs_le,
                          obs_ae,
                          pre_h,
                          pre_le):
    """
    Distance from a modelled (H, LE) point to the observed closure segment.

    In (H, LE) space the energy-balance closure line is H + LE = A_o, with
    A_o = Rn - G. Every correction that splits the closure gap between H and LE
    in non-negative shares moves the observed point onto a segment of that line,
    whose ends are the H-kept (residual LE) point (H_o, A_o - H_o) and the
    LE-kept point (A_o - LE_o, LE_o). The Bowen-ratio-preserving point lies
    between them. This function measures how far the model point is from that
    segment, so no single correction has to be chosen.

    The distance is split by rotating the axes into n = (1, 1)/sqrt(2), normal
    to the closure line, and t = (1, -1)/sqrt(2), along it.

    Parameters
    ----------
    obs_h, obs_le : float or array_like
        Observed, uncorrected H and LE (W m-2) that define the segment ends.
    obs_ae : float or array_like
        Observed available energy Rn - G (W m-2).
    pre_h, pre_le : float or array_like
        Modelled sensible and latent heat flux (W m-2).
        All arguments must be broadcastable to a common shape.

    Returns
    -------
    distance: array_like
        H, LE distance to the EBC segment
    d_ae: array_like
        Perpendicular distance to the EBC segment,
        related to errors in available energy retrieval.
        Positive d_ae means  H + LE above Rn − G.
    d_partitioning: array_like
        Parallel distance to the EBC segment,
        related to errors in H,LE partitioning.
        Positive means more H and less LE than the segment allows.

    Notes
    -----
    - If the model uses the tower's own Rn and G (A_mod = A_o), d_perp = 0 and
      D = sqrt(2) * (LE distance to [LE_raw, LE_res]), i.e. the one-dimensional
      interval metric.
    - Computed on the observed point at the time step being evaluated (e.g.
      daily means), not on ONEFlux LE_CORR/H_CORR, which close the balance only
      on average over their correction window.

    """
    # Remove NaNs
    valid = np.logical_and.reduce((np.isfinite(obs_h),
                                   np.isfinite(obs_le),
                                   np.isfinite(obs_ae),
                                   np.isfinite(pre_h),
                                   np.isfinite(pre_le)))
    obs_h = obs_h[valid]
    obs_le = obs_le[valid]
    obs_ae = obs_ae[valid]
    pre_h = pre_h[valid]
    pre_le = pre_le[valid]

    r2 = np.sqrt(2.0)
    d_ae = (pre_h + pre_le - obs_ae) / r2                   # to the closure line

    def along(h, le):
        """Coordinate along the closure line, t . (h, le), t = (1, -1)/sqrt(2)."""
        return (h - le) / r2

    s_a = along(obs_h, obs_ae - obs_h)                        # segment end: H kept
    s_b = along(obs_ae - obs_le, obs_le)                      # segment end: LE kept
    s_lo, s_hi = np.minimum(s_a, s_b), np.maximum(s_a, s_b)
    s_m = along(pre_h, pre_le)                             # projected model point

    d_partitioning = np.where(s_m < s_lo, s_m - s_lo,
                     np.where(s_m > s_hi, s_m - s_hi, 0.0))
    d_partitioning = np.where(
        np.isnan(s_m + s_lo + s_hi), np.nan, d_partitioning)  # propagate NaN

    distance = np.sqrt(d_ae**2 + d_partitioning**2)
    return distance, d_ae, d_partitioning


def _dist_point_segment(px, py, ax, ay, bx, by):
    """
    Euclidean distance from points to the segment A-B (vectorised).

    Parameters
    ----------
    px, py : float or ndarray
        Coordinates of the point(s).
    ax, ay, bx, by : float or ndarray
        Coordinates of the segment end points. A segment with A == B is
        treated as a single point.

    Returns
    -------
    ndarray
        Distance from each point to the closest point of the segment, in the
        units of the inputs. NaN where any input is NaN.
    """
    abx, aby = bx - ax, by - ay
    ab2 = abx ** 2 + aby ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.where(ab2 > 0, ((px - ax) * abx + (py - ay) * aby) / ab2, 0.0)
    t = np.clip(t, 0.0, 1.0)
    return np.hypot(px - (ax + t * abx), py - (ay + t * aby))


def join_fluxes_distance_triangle(obs_h,
                                  obs_le,
                                  obs_ae,
                                  pre_h,
                                  pre_le):
    """
    Distance from a modelled (pre_h, pre_le) point to the observed closure triangle.

    `joint_fluxes_distance` assumes that the observed available energy
    A_o = Rn - G is exact. Here that assumption is relaxed to a one-sided
    range: the true available energy may lie anywhere between obs_h + obs_le
    (the eddy-covariance fluxes are complete) and A_o (Rn - G is correct).
    In (H, LE) space the corrected observations then fill the right triangle
    with vertices

        P0 = (obs_h, obs_le)          raw (uncorrected) point
        P1 = (obs_ae - obs_le, obs_le)   LE kept, whole gap assigned to H
        P2 = (obs_h, obs_ae - obs_h)     H kept, whole gap assigned to LE

    i.e. every point (obs_h + x, obs_le + y) with x, y >= 0
    and x + y <= obs_ae - obs_h - obs_le.
    The edge P1-P2 is the closure segment of `hle_distance`, so the
    triangle contains it and the distance returned here is never larger.

    Parameters
    ----------
    obs_h, obs_le : float or array_like
        Observed, uncorrected H and LE (W m-2).
    obs_ae : float or array_like
        Observed available energy Rn - G (W m-2).
        All arguments must be broadcastable to a common shape.
    pre_h, pre_le : float or array_like
        Modelled sensible and latent heat flux (W m-2).

    Returns
    -------
    D_tri : ndarray
        Euclidean distance (W m-2, >= 0) from the model point to the triangle;
        0 when the point lies inside or on it.
    inside : ndarray of bool
        True where the model point lies inside or on the triangle.

    Notes
    -----
    - If the closure gap is negative (H_o + LE_o > A_o) the triangle is the
      mirror image, extending towards lower H and LE from the raw point.
    - With a zero gap the triangle collapses to the raw point.
    - The range is one-sided: it covers an overestimated Rn - G but not an
      underestimated one. A two-sided range would need an uncertainty of Rn - G,
      which the FLUXNET file does not provide.
    - A model inside the triangle must also have H_m >= H_o and LE_m >= LE_o
      (for a positive gap), so the triangle is not only an available-energy
      range but also forbids corrections that remove flux.

    """
    (obs_h, obs_le, obs_ae, pre_h, pre_le) = np.broadcast_arrays(
        *[np.asarray(v, float)
          for v in (obs_h, obs_le, obs_ae, pre_h, pre_le)])
    # Remove NaNs
    valid = np.logical_and.reduce((np.isfinite(obs_h),
                                   np.isfinite(obs_le),
                                   np.isfinite(obs_ae),
                                   np.isfinite(pre_h),
                                   np.isfinite(pre_le)))
    obs_h = obs_h[valid]
    obs_le = obs_le[valid]
    obs_ae = obs_ae[valid]
    pre_h = pre_h[valid]
    pre_le = pre_le[valid]
    gap = obs_ae - obs_h - obs_le
    p1x, p1y = obs_ae - obs_le, obs_le
    p2x, p2y = obs_h, obs_ae - obs_h

    d = np.minimum.reduce([
        _dist_point_segment(pre_h, pre_le, obs_h, obs_le, p1x, p1y),
        _dist_point_segment(pre_h, pre_le, p1x, p1y, p2x, p2y),
        _dist_point_segment(pre_h, pre_le, p2x, p2y, obs_h, obs_le),
    ])
    sgn = np.where(gap >= 0, 1.0, -1.0)
    x, y = sgn * (pre_h - obs_h), sgn * (pre_le - obs_le)
    inside = (x >= 0) & (y >= 0) & (x + y <= np.abs(gap)) & (gap != 0)
    return np.where(inside, 0.0, d), inside

