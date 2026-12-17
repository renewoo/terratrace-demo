"""
2c_sentinel_aws.py — NDWI / NDVI со спутника Sentinel-2 без аккаунта Copernicus.

То же, что 2b_sentinel_cdse.py, но снимки берутся из открытого архива Sentinel-2 L2A на Amazon S3
(sentinel-cogs, Element 84). Ключи не нужны, размер территории не ограничен: скрипт работает по плиткам
Sentinel-2 (100 x 100 км) и читает уменьшенные копии снимков (около 160 м на пиксель), поэтому быстрый.

Как считается (близко к 2b):
  - для каждой плитки берутся летние снимки в окне TIME_FROM..TIME_TO с облачностью не больше MAX_CLOUD;
  - пиксели с облаками, тенью, снегом и без данных выкидываются по маске SCL (те же классы, что в 2b);
  - из оставшихся снимков берётся медиана (так меньше влияние случайных облаков, чем у одного снимка);
  - NDWI = (зелёный − ближний ИК) / (зелёный + ближний ИК), NDVI = (ближний ИК − красный) / (ближний ИК + красный);
  - значение для сегмента — среднее в окне около 1 км вокруг его центра.

Запуск из папки с analyzed_segments.geojson:  python <путь>/2c_sentinel_aws.py
Нужно: pip install mgrs (кроме requirements-build.txt).
"""
import datetime as dt
import json
import re
import shutil
import warnings
from collections import defaultdict
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling

GEOJSON = "analyzed_segments.geojson"
CACHE = Path("_s2_cache")
TIME_FROM, TIME_TO = "2026-06-25", "2026-08-25"     # то же окно, что в 2b_sentinel_cdse.py
MAX_CLOUD = 60
MAX_SCENES = 8          # сколько самых малооблачных снимков брать на плитку
OVERVIEW_PX = 686       # размер уменьшенной копии плитки (109.8 км / 686 = 160 м на пиксель)
HALF_WIN = 3            # окно 7 x 7 пикселей вокруг центра сегмента (около 1 км)
BAD_SCL = [0, 1, 3, 8, 9, 10, 11]   # нет данных, брак, тень, облака, перистые, снег
BASE = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs"
LIST = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/?list-type=2&prefix="
HTTP = requests.Session()
HTTP.mount("https://", requests.adapters.HTTPAdapter(max_retries=requests.adapters.Retry(
    total=6, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["GET"])))
GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2", VSI_CACHE="TRUE")


def scenes_for(tile):
    """Список снимков (имя, облачность) для плитки MGRS вида 40VEK в окне дат."""
    zone, band, sq = tile[:2].lstrip("0"), tile[2], tile[3:]
    d0, d1 = dt.date.fromisoformat(TIME_FROM), dt.date.fromisoformat(TIME_TO)
    months = sorted({(d0.year, m) for m in range(d0.month, d1.month + 1)})
    out = []
    for y, m in months:
        prefix = f"sentinel-s2-l2a-cogs/{zone}/{band}/{sq}/{y}/{m}/"
        r = HTTP.get(LIST + prefix + "&delimiter=/", timeout=60)
        r.raise_for_status()
        for name in re.findall(r"<Prefix>[^<]*/([^/<]+_L2A)/</Prefix>", r.text):
            day = dt.date.fromisoformat(f"{name.split('_')[2][:4]}-{name.split('_')[2][4:6]}-{name.split('_')[2][6:8]}")
            if not (d0 <= day <= d1):
                continue
            try:
                j = HTTP.get(f"{BASE}/{zone}/{band}/{sq}/{y}/{m}/{name}/{name}.json", timeout=60).json()
            except Exception as e:          # у части снимков нет файла описания: пропускаем такой снимок
                print("     нет описания снимка", name, repr(e)[:80])
                continue
            p = j["properties"]
            cc = p.get("eo:cloud_cover", 100)
            if cc <= MAX_CLOUD and p.get("s2:nodata_pixel_percentage", 0) < 90:
                off = j["assets"]["green"].get("raster:bands", [{}])[0].get("offset", 0.0)
                out.append((cc, name, f"{BASE}/{zone}/{band}/{sq}/{y}/{m}/{name}", off))
    return sorted(out)[:MAX_SCENES]


def read_scene(url, offset):
    """Читает уменьшенные копии B03, B04, B08 и SCL. Возвращает (ndwi, ndvi, transform, crs)."""
    bands = {}
    for b in ("B03", "B04", "B08", "SCL"):
        with rasterio.open(f"{url}/{b}.tif") as ds:
            bands[b] = ds.read(1, out_shape=(OVERVIEW_PX, OVERVIEW_PX),
                               resampling=Resampling.nearest).astype("float32")
            if b == "B03":
                tr = ds.transform * ds.transform.scale(ds.width / OVERVIEW_PX, ds.height / OVERVIEW_PX)
                crs = ds.crs
    bad = np.isin(bands["SCL"], BAD_SCL) | (bands["B03"] == 0)
    # В метаданных архива указан сдвиг -0.1 (offset), но проверка по лесу (SCL = 4) показала, что в самих
    # файлах значения уже без сдвига: зелёный около 440, ближний ИК около 2800, как у отражения 0.044 и 0.28.
    # Со сдвигом NDWI уходил за пределы -1..1, поэтому offset не применяется (параметр оставлен для проверки).
    g, r, n = [bands[b] * 1e-4 for b in ("B03", "B04", "B08")]
    with np.errstate(divide="ignore", invalid="ignore"):
        ndwi = (g - n) / (g + n + 1e-6)
        ndvi = (n - r) / (n + r + 1e-6)
    ndwi[bad], ndvi[bad] = np.nan, np.nan
    return ndwi, ndvi, tr, crs


def main():
    import mgrs
    gdf = gpd.read_file(GEOJSON).to_crs(4326)
    metric = gdf.estimate_utm_crs()
    cent = gpd.GeoSeries(gdf.to_crs(metric).geometry.centroid, crs=metric).to_crs(4326)
    m = mgrs.MGRS()
    by_tile = defaultdict(list)
    for i, (x, y) in enumerate(zip(cent.x, cent.y)):
        by_tile[m.toMGRS(y, x, MGRSPrecision=0)].append(i)
    CACHE.mkdir(exist_ok=True)
    print(f"Сегментов: {len(gdf)}, плиток Sentinel-2: {len(by_tile)}")

    ndwi_out, ndvi_out = [None] * len(gdf), [None] * len(gdf)
    used = set()
    with rasterio.Env(**GDAL_ENV):
        for k, (tile, idx) in enumerate(sorted(by_tile.items())):
            done = CACHE / f"{tile}_{len(idx)}.json"       # уже посчитанные плитки при повторном запуске не качаются
            if done.exists():
                vals = json.loads(done.read_text(encoding="utf-8"))
                for i, (a, b) in zip(idx, vals):
                    ndwi_out[i], ndvi_out[i] = a, b
                print(f"  {k + 1}/{len(by_tile)} плитка {tile}: из кэша")
                continue
            sc = scenes_for(tile)
            print(f"  {k + 1}/{len(by_tile)} плитка {tile}: сегментов {len(idx)}, снимков {len(sc)}")
            if not sc:
                continue
            stack_w, stack_v, tr, crs = [], [], None, None
            for cc, name, url, off in sc:
                try:
                    a, b, tr, crs = read_scene(url, off)
                except Exception as e:
                    print("     пропускаю снимок", name, repr(e)[:120])
                    continue
                stack_w.append(a)
                stack_v.append(b)
                used.add(name)
            if not stack_w:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                w_med, v_med = np.nanmedian(stack_w, axis=0), np.nanmedian(stack_v, axis=0)
            pts = gpd.GeoSeries(cent.iloc[idx].values, crs=4326).to_crs(crs)
            inv = ~tr
            for i, p in zip(idx, pts):
                c, r = inv * (p.x, p.y)
                r, c = int(r), int(c)
                r0, r1 = max(r - HALF_WIN, 0), min(r + HALF_WIN + 1, OVERVIEW_PX)
                c0, c1 = max(c - HALF_WIN, 0), min(c + HALF_WIN + 1, OVERVIEW_PX)
                if r0 >= r1 or c0 >= c1:
                    continue
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    a, b = np.nanmean(w_med[r0:r1, c0:c1]), np.nanmean(v_med[r0:r1, c0:c1])
                ndwi_out[i] = None if np.isnan(a) else round(float(a), 4)
                ndvi_out[i] = None if np.isnan(b) else round(float(b), 4)
            done.write_text(json.dumps([[ndwi_out[i], ndvi_out[i]] for i in idx]), encoding="utf-8")

    shutil.copy(GEOJSON, GEOJSON.replace(".geojson", "_backup.geojson"))
    gdf["satellite_ndwi"] = ndwi_out
    gdf["satellite_ndvi"] = ndvi_out
    gdf["satellite_date"] = f"{TIME_FROM}..{TIME_TO}"
    gdf["satellite_scene"] = "Sentinel-2 L2A (AWS, медиана снимков)"
    gdf.to_file(GEOJSON, driver="GeoJSON")
    missing = sum(v is None for v in ndwi_out)
    print(f"\nУСПЕХ! Индексы посчитаны для {len(gdf) - missing} из {len(gdf)} сегментов "
          f"(без данных: {missing}), снимков использовано: {len(used)}.")


if __name__ == "__main__":
    main()
