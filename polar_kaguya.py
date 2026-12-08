"""
polar_kaguya.py -- extend the Kaguya FeO, plagioclase and OMAT inputs from +/-50 deg to the +/-70 deg
study area with the polar maps of Lemelin, Lucey & Camon (2022, PSJ 3:63).

Data: Zenodo 10.5281/zenodo.5847000, files gridded_{feo,omat,plagioclase}_mosaic_{north,south}_pole.tif(f)
(Kaguya Spectral Profiler + LOLA, 1000 m/pixel, polar stereographic, 50-90 deg N/S, no-data = -10).
Download the six zips into data/lemelin2022/zips/ and unzip the .tif/.tiff files into data/lemelin2022/tif/.

Georeferencing: the GeoTIFF tags are missing (FeO, OMAT) or placeholder (plagioclase), so the grid is taken
from the image itself: 2529 x 2529 px at 1 km, centred on the pole; its half-width (1264.5 km) equals the
stereographic radius of the 50 deg circle (2 R tan 20 deg = 1264.7 km). The stored rows run opposite to the
usual polar-stereographic convention; this orientation was picked from all 8 flips/rotations because it is
the only one where polar FeO anti-correlates with WAC 643 nm reflectance (r = -0.78 N, -0.81 S) and matches
the +/-50 deg Lemelin et al. (2016) MI map along the 50 deg seam (r = 0.92 N, 0.90 S across longitude).
check_seam() re-tests the seam for every product.

Merged inputs: |lat| < 50 -> MI maps already used (data/derived/kaguya_*.npy); 50 <= |lat| < 70 -> these maps.
"""
import numpy as np
from PIL import Image

import lunar_thorium as lt
import extra_features as ef

Image.MAX_IMAGE_PIXELS = None
SRC = lt.DATA / "lemelin2022" / "tif"
FILES = {"feo_wt": "gridded_feo_mosaic_{}_pole.tif", "omat": "gridded_omat_mosaic_{}_pole.tif",
         "plagioclase_wt": "gridded_plagioclase_mosaic_{}_pole.tiff"}
MI = {"feo_wt": "FeOWeightPercent", "omat": "OpticalMaturityIndex", "plagioclase_wt": "PlagioclasePercent"}
NODATA = -10.0
NLAT, NLON = ef.NLAT, ef.NLON


def grid_polar(col, pole):
    """One polar map averaged into the 2 deg regions (NaN outside 50-90 deg or with < 100 px)."""
    a = np.array(Image.open(SRC / FILES[col].format(pole)), dtype=np.float64)[::-1, :]   # see docstring
    n = a.shape[0]
    c = (np.arange(n) + 0.5 - n / 2) * 1000.0
    X, Y = np.meshgrid(c, -c)
    lat = 90 - np.rad2deg(2 * np.arctan(np.hypot(X, Y) / (2 * lt.MOON_R)))
    if pole == "north":
        lon = np.rad2deg(np.arctan2(X, -Y))
    else:
        lon, lat = np.rad2deg(np.arctan2(X, Y)), -lat
    v = np.isfinite(a) & (a > NODATA + 1) & (np.abs(lat) >= 50)
    ri = np.clip(((90 - lat[v]) // lt.REGION_DEG).astype(int), 0, NLAT - 1)
    ci = np.clip(((lt.to_pm180(lon[v]) + 180) // lt.REGION_DEG).astype(int), 0, NLON - 1)
    idx = ri * NLON + ci
    tot = np.bincount(idx, a[v], NLAT * NLON)
    cnt = np.bincount(idx, minlength=NLAT * NLON)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt >= 100, tot / cnt, np.nan)


def polar(col):
    def build():
        n, s = grid_polar(col, "north"), grid_polar(col, "south")
        return np.where(np.isfinite(n), n, s)
    return ef.cached(f"lemelin2022_{col}", build)


def merged(col):
    """MI (|lat|<50) + Lemelin 2022 polar (50-90), on the 2 deg grid."""
    lat = np.repeat(lt.regional_grid()[0], NLON)
    mi = ef.cached(f"kaguya_{MI[col]}", lambda: ef.kaguya(MI[col]))
    return np.where(np.abs(lat) < 50, mi, polar(col))


def check_seam():
    """Polar 50-52 deg row vs MI 48-50 deg row, per product and pole. The MI 46-48 vs 48-50 rows give the
    ordinary change between neighbouring rows for comparison."""
    rows = []
    for col in FILES:
        P = polar(col).reshape(NLAT, NLON)
        M = ef.cached(f"kaguya_{MI[col]}", None).reshape(NLAT, NLON)
        for pole, rp, rm, rm2 in [("north", 19, 20, 21), ("south", 70, 69, 68)]:
            ok = np.isfinite(P[rp]) & np.isfinite(M[rm])
            ok2 = np.isfinite(M[rm]) & np.isfinite(M[rm2])
            rows.append({"input": col, "pole": pole,
                         "polar_50_52_mean": np.nanmean(P[rp]), "MI_48_50_mean": np.nanmean(M[rm]),
                         "seam_diff": np.nanmean(P[rp][ok] - M[rm][ok]),
                         "seam_r_across_lon": np.corrcoef(P[rp][ok], M[rm][ok])[0, 1],
                         "MI_neighbour_rows_diff": np.nanmean(M[rm][ok2] - M[rm2][ok2]),
                         "MI_neighbour_rows_r": np.corrcoef(M[rm][ok2], M[rm2][ok2])[0, 1]})
    return rows


if __name__ == "__main__":
    import pandas as pd
    print(pd.DataFrame(check_seam()).to_string(index=False, float_format=lambda v: f"{v:7.3f}"))
