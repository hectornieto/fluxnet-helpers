import numpy as np
import decimal


def cumulative_contribution(h, x):
    """

    Parameters
    ----------
    h
    x

    Returns
    -------

    https://link.springer.com/article/10.1007/s00704-017-2326-z
    """
    
    cumm_x = x**2 / (x**2 + h**2)
    return cumm_x
    

def circle(r, steps=100):
    xs = np.linspace(0, r, steps)
    # y**2 + x**2 = r**2
    ys = np.sqrt(r**2 - xs**2)
    return xs, ys

def footprint_2d(xs, footprint_1d):
    coords = np.block([-np.flip(xs), 0, xs])
    x_coord, y_coord = np.meshgrid(coords, coords)
    quadrant = np.full(x_coord.shape, np.nan)
    radii = np.sqrt(x_coord ** 2 + y_coord**2)
    for x, f in zip(xs, footprint_1d):
        valid = np.logical_and(np.isnan(quadrant), x >= radii)
        quadrant[valid] = f

    quadrant = quadrant / np.nansum(quadrant)
    return x_coord, y_coord, quadrant


def footprint_1d(h, dx=1, max_x=100):
    dists = np.arange(0, max_x, dx)
    f_0 = 0.0
    footprint = []
    xs = []
    for dist in dists:
        xs.append(dist + dx)
        f_1 = cumulative_contribution(h, dist + dx)
        footprint.append(f_1 - f_0)
        f_0 = f_1

    footprint = np.array(footprint)
    footprint = footprint / np.sum(footprint)
    return np.array(xs), footprint

