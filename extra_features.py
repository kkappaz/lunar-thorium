"""
extra_features.py -- build (and cache) extra 2-deg input layers for the
thorium models.  Every layer is averaged onto the same 2x2-deg grid as
lunar_thorium.py (row 0 = 90N, lon -180..180 E) and cached as a small .npy in
data/derived/, so the big source rasters never have to be kept on disk.

Layers
  WAC colors    LROC WAC Hapke-normalized 321/360/415/566/604/689 nm (same
                tiles/format as the 643 nm band already used), +/-70 lat
  Roughness     from LOLA: relief (std of 16 ppd elevation inside a region),
                slope spread (std of 16 ppd slope), mean slope at 64 ppd (~0.5 km)
  Paper layers  (the data sets used by Nagihara 2025, PSJ 6:30)
                * GRAIL crustal thickness, Model 3 (Wieczorek et al. 2013)
                * Kaguya MI plagioclase wt%, FeO wt%, optical maturity
                  (Lemelin et al. 2016/2022; 4 ppd versions, +/-50 lat only)
                * impact-basin geometry from the Neumann et al. (2015) catalog
                  (data/neumann2015_basins.csv): ejecta-thickness index,
                  normalized distance to the nearest basin, distance to Imbrium.
                The paper's Th-anomaly column is NOT used (it is derived from
                thorium, including the farside).

Run:  python extra_features.py     (downloads ~7 GB once, streams, keeps ~1 MB)
"""
import io
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image

import lunar_thorium as lt

DER = lt.DATA / "derived"
WAC_BANDS = [321, 360, 415, 566, 604, 689]
KAGUYA_BASE = ("https://asc-pds-services.s3.us-west-2.amazonaws.com/mosaic/"
               "Lunar_MI_mineral_maps/4ppd/Lunar_Kaguya_MIMap_MineralDeconv_{}_50N50S.tif")
KAGUYA = {"plagioclase_wt": "PlagioclasePercent", "feo_wt": "FeOWeightPercent",
          "omat": "OpticalMaturityIndex"}
GRAIL_URL = "https://zenodo.org/api/records/997347/files/GRAILCrustalThicknessArchive.zip/content"
LDEM64 = lt.LOLA_BASE + "ldem_64.img"
NLAT, NLON = int(180 / lt.REGION_DEG), int(360 / lt.REGION_DEG)
R_KM = lt.MOON_R / 1000


def cached(name, fn):
    p = DER / f"{name}.npy"
    if p.exists():
        return np.load(p)
    v = np.asarray(fn(), dtype=float).ravel()
    assert v.size == NLAT * NLON, (name, v.size)
    np.save(p, v)
    print(f"  cached {p.name}")
    return v


def stream_to_temp(url):
    """Download to a temporary file (deleted by the caller)."""
    tmp = tempfile.NamedTemporaryFile(delete=False, dir=DER, suffix=".part")
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        for chunk in r.iter_content(1 << 22):
            tmp.write(chunk)
    tmp.close()
    return Path(tmp.name)


# ---------------------------------------------------------------- WAC colors
def wac_band(band):
    """Same reader as lt.load_wac_reflectance, for another band; each tile is
    streamed to a temp file, aggregated, and deleted."""
    total, count = np.zeros(NLAT * NLON), np.zeros(NLAT * NLON)
    for t in lt.WAC_TILES:
        name = t.replace("643NM", f"{band}NM")
        path = stream_to_temp(lt.WAC_BASE + name + ".IMG")
        try:
            with open(path, "rb") as f:
                head = f.read(40000).decode("latin-1")
            rec = int(lt.pds3_value(head, "RECORD_BYTES"))
            start = int(lt.pds3_value(head, r"\^IMAGE"))
            ny, nx = int(lt.pds3_value(head, "LINES")), int(lt.pds3_value(head, "LINE_SAMPLES"))
            ppd = lt.pds3_value(head, "MAP_RESOLUTION")
            lpo = lt.pds3_value(head, "LINE_PROJECTION_OFFSET")
            spo = lt.pds3_value(head, "SAMPLE_PROJECTION_OFFSET")
            clon = lt.pds3_value(head, "CENTER_LONGITUDE")
            assert "PC_REAL" in head and lt.pds3_value(head, "SAMPLE_BITS") == 32
            r = np.fromfile(path, dtype="<f4", offset=(start - 1) * rec, count=ny * nx).reshape(ny, nx)
            valid = np.isfinite(r) & (r > -1e30)
            lat = (lpo - np.arange(ny)) / ppd
            lon = lt.to_pm180(clon + (np.arange(nx) - spo) / ppd)
            ri = np.clip(((90 - lat) // lt.REGION_DEG).astype(int), 0, NLAT - 1)
            ci = np.clip(((lon + 180) // lt.REGION_DEG).astype(int), 0, NLON - 1)
            idx = (ri[:, None] * NLON + ci[None, :])[valid]
            total += np.bincount(idx, weights=r[valid].astype(np.float64), minlength=NLAT * NLON)
            count += np.bincount(idx, minlength=NLAT * NLON)
            print(f"  {name}: {valid.mean():.1%} valid")
        finally:
            path.unlink()
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count >= 0.5 * (lt.REGION_DEG * 76) ** 2, total / count, np.nan)


# ---------------------------------------------------------------- roughness
def lola_grid(path_or_bytes, ny, nx, scale=0.5):
    z = np.fromfile(path_or_bytes, dtype="<i2").reshape(ny, nx).astype(np.float64) * scale
    return np.roll(z, nx // 2, axis=1)


def slope_deg(z, ppd):
    ny, nx = z.shape
    lat_c = 90 - (np.arange(ny) + 0.5) / ppd
    dy = lt.MOON_R * np.deg2rad(1 / ppd)
    dx = (lt.MOON_R * np.cos(np.deg2rad(lat_c)) * np.deg2rad(1 / ppd))[:, None]
    dzdx = (np.roll(z, -1, axis=1) - np.roll(z, 1, axis=1)) / (2 * dx)
    dzdy = np.gradient(z, dy, axis=0)
    return np.degrees(np.arctan(np.hypot(dzdx, dzdy)))


def block_std(grid, k):
    ny, nx = grid.shape
    return np.nanstd(grid.reshape(ny // k, k, nx // k, k), axis=(1, 3))


def roughness16():
    z = lola_grid(lt.DATA / "ldem_16.img", 2880, 5760)
    s = slope_deg(z, 16)
    k = int(lt.REGION_DEG * 16)
    return block_std(z, k).ravel() / 1000, block_std(s, k).ravel()


def slope64():
    """Mean slope at 64 ppd (~0.47 km baseline). Streamed; processed in
    latitude strips to keep memory low."""
    path = stream_to_temp(LDEM64)
    try:
        ny, nx, ppd = 11520, 23040, 64
        z = np.memmap(path, dtype="<i2", mode="r", shape=(ny, nx))
        k = int(lt.REGION_DEG * ppd)
        out = np.zeros((NLAT, NLON))
        for i in range(NLAT):
            rows = slice(max(i * k - 1, 0), min((i + 1) * k + 1, ny))
            zz = np.roll(np.asarray(z[rows], dtype=np.float64) * 0.5, nx // 2, axis=1)
            lat_c = 90 - (np.arange(rows.start, rows.stop) + 0.5) / ppd
            dy = lt.MOON_R * np.deg2rad(1 / ppd)
            dx = (lt.MOON_R * np.cos(np.deg2rad(lat_c)) * np.deg2rad(1 / ppd))[:, None]
            dzdx = (np.roll(zz, -1, axis=1) - np.roll(zz, 1, axis=1)) / (2 * dx)
            dzdy = np.gradient(zz, dy, axis=0)
            s = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
            s = s[(i * k - rows.start):(i * k - rows.start + k)]
            out[i] = s.reshape(k, NLON, k).mean(axis=(0, 2))
        del z
        return out
    finally:
        path.unlink()


# ---------------------------------------------------------------- paper layers
def grail_thickness():
    """Model 3 total crustal thickness (km); the archive grid is 721 x 1441
    (0.25 deg, 90N..90S, 0..360E inclusive of both edges)."""
    raw = requests.get(GRAIL_URL, timeout=600).content
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        txt = zf.read("GRAILCrustalThicknessArchive/Data/Model3_thick.dat")
    g = np.loadtxt(io.BytesIO(txt)).reshape(721, 1441)
    lat = 90 - 0.25 * np.arange(721)
    lon = lt.to_pm180(0.25 * np.arange(1441))
    LON, LAT = np.meshgrid(lon, lat)
    keep = (np.abs(LAT) < 90) & (np.arange(1441)[None, :] < 1440)  # drop duplicated edges
    ri = np.clip(((90 - LAT) // lt.REGION_DEG).astype(int), 0, NLAT - 1)[keep]
    ci = np.clip(((LON + 180) // lt.REGION_DEG).astype(int), 0, NLON - 1)[keep]
    idx = ri * NLON + ci
    return np.bincount(idx, g[keep], NLAT * NLON) / np.bincount(idx, minlength=NLAT * NLON)


def kaguya(product):
    """4 ppd Kaguya MI mineral map, 50N-50S, -180..180 or 0..360 (checked
    from the GeoTIFF tie point). Fill values -> NaN."""
    raw = requests.get(KAGUYA_BASE.format(product), timeout=300).content
    im = Image.open(io.BytesIO(raw))
    a = np.array(im, dtype=np.float64)
    tags = im.tag_v2
    scale = tags.get(33550)        # ModelPixelScale
    tie = tags.get(33922)          # ModelTiepoint (i, j, k, x, y, z)
    ny, nx = a.shape
    # Coordinates may be degrees or metres (equirectangular, Moon radius 1737.4 km)
    x0, y0, dxs, dys = tie[3], tie[4], scale[0], scale[1]
    if abs(x0) > 1000:  # metres -> degrees
        m_per_deg = 2 * np.pi * 1737400 / 360
        x0, y0, dxs, dys = x0 / m_per_deg, y0 / m_per_deg, dxs / m_per_deg, dys / m_per_deg
    lat = y0 - (np.arange(ny) + 0.5) * dys
    lon = lt.to_pm180(x0 + (np.arange(nx) + 0.5) * dxs)
    valid = np.isfinite(a) & (a > -1e3) & (a < 1e6)
    if product != "OpticalMaturityIndex":
        valid &= a >= 0
    ri = np.clip(((90 - lat) // lt.REGION_DEG).astype(int), 0, NLAT - 1)
    ci = np.clip(((lon + 180) // lt.REGION_DEG).astype(int), 0, NLON - 1)
    idx = (ri[:, None] * NLON + ci[None, :])[valid]
    tot = np.bincount(idx, a[valid], NLAT * NLON)
    cnt = np.bincount(idx, minlength=NLAT * NLON)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(cnt >= 0.5 * (lt.REGION_DEG * 4) ** 2, tot / cnt, np.nan)
    print(f"  Kaguya {product}: {ny}x{nx}, lat {lat.min():.1f}..{lat.max():.1f}, "
          f"lon {lon.min():.1f}..{lon.max():.1f}, median {np.nanmedian(out):.3g}")
    return out


def basin_features():
    """Geometry-only features from the Neumann et al. (2015) basin catalog.
      ejecta_index    sum over basins of R*(d/R)^-3 outside the rim, R inside
                      (McGetchin et al. 1973 ejecta-thickness scaling), in km;
                      log10 is used.
      basin_dist_norm min over basins of d/R (<1 = inside a basin rim)
      dist_imbrium_km great-circle distance to the Imbrium centre (Nagihara
                      2025: Imbrium ejecta reach ~2800 km)."""
    b = pd.read_csv(lt.DATA / "neumann2015_basins.csv")
    lat, lon = lt.regional_grid()
    LON, LAT = np.meshgrid(lon, lat)
    la, lo = np.deg2rad(LAT.ravel())[:, None], np.deg2rad(LON.ravel())[:, None]
    bla, blo = np.deg2rad(b.lat_n.to_numpy())[None], np.deg2rad(b.lon_e.to_numpy())[None]
    d = 2 * np.arcsin(np.sqrt(np.sin((la - bla) / 2) ** 2 +
                              np.cos(la) * np.cos(bla) * np.sin((lo - blo) / 2) ** 2)) * R_KM
    R = b.diameter_km.to_numpy()[None] / 2
    x = d / R
    ej = np.where(x <= 1, R, R * np.maximum(x, 1) ** -3).sum(axis=1)
    imb = b.name.eq("Imbrium").to_numpy()
    return np.log10(ej), x.min(axis=1), d[:, imb][:, 0]


# ---------------------------------------------------------------- assemble
def build_table():
    DER.mkdir(exist_ok=True)
    lat, lon = lt.regional_grid()
    LON, LAT = np.meshgrid(lon, lat)
    t = pd.DataFrame({"lat": LAT.ravel(), "lon": LON.ravel()})
    for b in WAC_BANDS:
        t[f"refl_{b}nm"] = cached(f"wac_{b}", lambda b=b: wac_band(b))
    with np.errstate(invalid="ignore", divide="ignore"):
        t["ratio_321_415"] = t.refl_321nm / t.refl_415nm
        t["ratio_415_689"] = t.refl_415nm / t.refl_689nm
        t["ratio_566_689"] = t.refl_566nm / t.refl_689nm
    rel, ssd = None, None
    t["relief_km"] = cached("relief16", lambda: roughness16()[0])
    t["slope_sd_deg"] = cached("slope_sd16", lambda: roughness16()[1])
    t["slope_500m_deg"] = cached("slope64", slope64)
    t["crust_thickness_km"] = cached("grail_m3_thick", grail_thickness)
    for col, prod in KAGUYA.items():
        t[col] = cached(f"kaguya_{prod}", lambda p=prod: kaguya(p))
    ej, dn, di = basin_features()  # cheap, not cached (catalog may be edited)
    t["basin_ejecta_log10"], t["basin_dist_norm"], t["dist_imbrium_km"] = ej, dn, di
    return t


if __name__ == "__main__":
    t = build_table()
    m = (t.lat.abs() < 70)
    print(t[m].describe().T.to_string(float_format=lambda v: f"{v:9.3f}"))
