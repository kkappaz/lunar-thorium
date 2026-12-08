"""
qiu_feo.py -- second, independent FeO source for 48-70 deg N/S: the CNN FeO map of Qiu, Yan & Liu (2025,
Commun. Earth Environ. 6:940), Zenodo 10.5281/zenodo.15742746 ("CNN FeO.tif", Clementine UVVIS based).

The file is one 24 GB global GeoTIFF (BigTIFF, 109165 x 54581 float32, uncompressed, 128 x 128 tiles,
0.0033 deg ~ 100 m pixels, origin -180 E / 90 N, no-data -3.4e38). Instead of downloading it, one full tile
row (128 pixel rows = 0.42 deg of latitude) through the centre of each 2 deg band is fetched with one HTTP
range request (Zenodo rate-limits many small requests). Each region value is therefore the mean of a
0.42 x 2 deg strip, ~21% of the region: a SAMPLE of the region, not its full mean.

Use: the cached array data/derived/qiu2025_cnn_feo_sampled.npy (48-70 deg only) is compared with
Lemelin et al. (2022) FeO in sensitivity_tests.py and swapped in for it in one run.
Run:  python qiu_feo.py   (22 range requests, ~1.2 GB)
"""
import time
import numpy as np
import requests

import lunar_thorium as lt
import extra_features as ef

URL = "https://zenodo.org/api/records/15742746/files/CNN%20FeO.tif/content"
W, H, TILE = 109165, 54581, 128
LON0, LAT0, PIX = -180.0, 89.99957569650887, 0.0032977742834280795
NX = -(-W // TILE)
OFFSETS_AT, N_TILES = 23884814310, 364231            # TileOffsets array (from the BigTIFF IFD)
NLAT, NLON = ef.NLAT, ef.NLON
S = requests.Session()


def rng(a, n, tries=8):
    for i in range(tries):
        r = S.get(URL, headers={"Range": f"bytes={a}-{a + n - 1}"}, timeout=600)
        if r.status_code != 429:
            break
        wait = max(int(r.headers.get("Retry-After", 0)), 60 * (i + 1))   # Zenodo may say 0; back off anyway
        print(f"  rate-limited by Zenodo, waiting {wait} s", flush=True)
        time.sleep(wait)
    r.raise_for_status()
    assert len(r.content) == n, (a, n, len(r.content))
    return r.content


def build():
    offs = np.frombuffer(rng(OFFSETS_AT, N_TILES * 8), "<u8").reshape(-1, NX)
    lat_c, lon_c = lt.regional_grid()
    tot, cnt = np.zeros(NLAT * NLON), np.zeros(NLAT * NLON)
    lon_px = LON0 + (np.arange(NX * TILE) + 0.5) * PIX
    ci_px = np.clip(((lon_px + 180) // lt.REGION_DEG).astype(int), 0, NLON - 1)
    for ri, la in enumerate(lat_c):
        if not 48 <= abs(la) <= 70:
            continue
        tr = int((LAT0 - la) / PIX) // TILE                  # tile row through the band centre
        row = offs[tr]
        assert np.all(np.diff(row.astype(np.int64)) == TILE * TILE * 4), "tile row not contiguous"
        raw = np.frombuffer(rng(int(row[0]), NX * TILE * TILE * 4), "<f4")
        a = raw.reshape(NX, TILE, TILE).transpose(1, 0, 2).reshape(TILE, NX * TILE).astype(float)
        a[(a < -1e30) | ~np.isfinite(a)] = np.nan
        a[:, W:] = np.nan                                    # padding past the image edge
        ok = np.isfinite(a)
        k = ri * NLON + np.broadcast_to(ci_px, a.shape)[ok]
        tot += np.bincount(k, a[ok], NLAT * NLON)
        cnt += np.bincount(k, minlength=NLAT * NLON)
        print(f"  band {la:+.0f} deg: tile row {tr}, {ok.mean():.0%} valid, mean {np.nanmean(a):.2f} wt%", flush=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, tot / cnt, np.nan)


def qiu_feo():
    return ef.cached("qiu2025_cnn_feo_sampled", build)


if __name__ == "__main__":
    v = qiu_feo()
    print(f"  regions with values: {np.isfinite(v).sum()}, median FeO {np.nanmedian(v):.2f} wt%")
