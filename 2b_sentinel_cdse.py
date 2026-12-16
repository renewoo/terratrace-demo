import os
import shutil
import time
import warnings
from getpass import getpass

import geopandas as gpd
import numpy as np
import requests
import urllib3.util.connection as _uc
_uc.HAS_IPV6 = False      # только IPv4: на некоторых домашних сетях IPv6 «зависает»
from rasterio.io import MemoryFile

GEOJSON = "analyzed_segments.geojson"
TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
PROCESS_URL = "https://sh.dataspace.copernicus.eu/api/v1/process"
TIME_FROM, TIME_TO = "2026-06-25T00:00:00Z", "2026-08-25T23:59:59Z"
MAX_CLOUD = 60
RES_M = 150

EVALSCRIPT_INDEX = """
//VERSION=3
function setup() {
  return { input: [{bands: ["B03", "B04", "B08", "SCL", "dataMask"]}],
           output: {bands: 3, sampleType: "FLOAT32"} };
}
function evaluatePixel(s) {
  var bad = s.dataMask == 0 || [0, 1, 3, 8, 9, 10, 11].indexOf(s.SCL) >= 0;
  if (bad) return [-9999, -9999, 0];
  return [(s.B03 - s.B08) / (s.B03 + s.B08 + 1e-6),
          (s.B08 - s.B04) / (s.B08 + s.B04 + 1e-6), 1];
}
"""

EVALSCRIPT_RGB = """
//VERSION=3
function setup() {
  return { input: ["B02", "B03", "B04"], output: {bands: 3} };
}
function evaluatePixel(s) { return [2.5 * s.B04, 2.5 * s.B03, 2.5 * s.B02]; }
"""

client_id = os.environ.get("CDSE_ID") or input("Client ID: ").strip()
client_secret = os.environ.get("CDSE_SECRET") or getpass("Client Secret (ввод скрыт): ").strip()

print("Загружаю нарезанные сегменты...")
gdf = gpd.read_file(GEOJSON).to_crs(4326)
minx, miny, maxx, maxy = gdf.total_bounds
print(f"Границы района: {minx:.3f}, {miny:.3f} -> {maxx:.3f}, {maxy:.3f}")

mid_lat = (miny + maxy) / 2
width = int((maxx - minx) * 111320 * np.cos(np.radians(mid_lat)) / RES_M)
height = int((maxy - miny) * 111320 / RES_M)
width, height = min(max(width, 100), 2500), min(max(height, 100), 2500)
print(f"Размер растра: {width} x {height} px")

print("Получаю токен доступа...")
tr = None
for attempt in range(1, 6):                          # до 5 попыток, ждём ответ до 2 минут
    try:
        tr = requests.post(TOKEN_URL, data={"grant_type": "client_credentials",
                                            "client_id": client_id, "client_secret": client_secret},
                           timeout=120)
        break
    except requests.RequestException as e:
        print(f"   попытка {attempt} из 5: сервер входа не отвечает ({type(e).__name__}), жду 30 секунд...")
        time.sleep(30)
if tr is None:
    raise SystemExit("Сервер входа Copernicus не отвечает. Попробуйте позже или через другую сеть (например, раздачу с телефона).")
if tr.status_code != 200:
    raise SystemExit(f"Токен не получен ({tr.status_code}): {tr.text[:300]}")
headers = {"Authorization": f"Bearer {tr.json()['access_token']}"}


def process(evalscript, fmt):
    body = {
        "input": {
            "bounds": {"bbox": [minx, miny, maxx, maxy],
                       "properties": {"crs": "http://www.opengis.net/def/crs/EPSG/0/4326"}},
            "data": [{"type": "sentinel-2-l2a",
                      "dataFilter": {"timeRange": {"from": TIME_FROM, "to": TIME_TO},
                                     "mosaickingOrder": "leastCC",
                                     "maxCloudCoverage": MAX_CLOUD}}],
        },
        "output": {"width": width, "height": height,
                   "responses": [{"identifier": "default", "format": {"type": fmt}}]},
        "evalscript": evalscript,
    }
    for attempt in range(1, 5):                      # до 4 попыток: сервер Copernicus часто «засыпает»
        try:
            r = requests.post(PROCESS_URL, headers=headers, json=body, timeout=300)
        except requests.RequestException as e:
            print(f"   попытка {attempt}: нет ответа ({type(e).__name__}), жду 30 секунд и пробую снова...")
            time.sleep(30)
            continue
        if r.status_code == 200:
            return r.content
        if r.status_code in (429, 500, 502, 503, 504):
            print(f"   попытка {attempt}: сервер занят (код {r.status_code}), жду 30 секунд...")
            time.sleep(30)
            continue
        raise SystemExit(f"Ошибка Process API ({r.status_code}): {r.text[:500]}")
    raise SystemExit("Copernicus не ответил за 4 попытки. Запустите позже (лучше вечером или утром).")


print("Запрашиваю цветной снимок для проверки...")
with open("satellite_preview.jpg", "wb") as fh:
    fh.write(process(EVALSCRIPT_RGB, "image/jpeg"))

print("Запрашиваю NDWI / NDVI (Sentinel-2, может занять 1–2 минуты)...")
content = process(EVALSCRIPT_INDEX, "image/tiff")
with MemoryFile(content) as mf, mf.open() as ds:
    arr = ds.read().astype("float32")
ndwi_grid, ndvi_grid, valid = arr[0], arr[1], arr[2]
ndwi_grid[valid == 0] = np.nan
ndvi_grid[valid == 0] = np.nan
print(f"Годных пикселей: {100 * np.mean(valid > 0):.0f}%")
if np.mean(valid > 0) < 0.05:
    raise SystemExit("Почти все пиксели закрыты облаками/снегом. Расширьте даты или поднимите MAX_CLOUD.")

_utm = gdf.estimate_utm_crs()
cent = gpd.GeoSeries(gdf.to_crs(_utm).geometry.centroid, crs=_utm).to_crs(4326)


def sample(grid):
    h, w = grid.shape
    out = []
    for cx, cy in zip(cent.x, cent.y):
        px = int(np.clip(((cx - minx) / (maxx - minx)) * (w - 1), 2, w - 3))
        py = int(np.clip(((maxy - cy) / (maxy - miny)) * (h - 1), 2, h - 3))
        patch = grid[py - 3:py + 4, px - 3:px + 4]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            val = np.nanmean(patch)
        out.append(None if np.isnan(val) else round(float(val), 4))
    return out


shutil.copy(GEOJSON, GEOJSON.replace(".geojson", "_backup.geojson"))
gdf["satellite_ndwi"] = sample(ndwi_grid)
gdf["satellite_ndvi"] = sample(ndvi_grid)
gdf["satellite_date"] = f"{TIME_FROM[:10]}..{TIME_TO[:10]}"
gdf["satellite_scene"] = "Sentinel-2 L2A (Copernicus)"
gdf.to_file(GEOJSON, driver="GeoJSON")

missing = int(gdf["satellite_ndwi"].isna().sum())
print(f"\nУСПЕХ! Индексы посчитаны для {len(gdf) - missing} из {len(gdf)} сегментов (без данных: {missing}).")
print("Откройте satellite_preview.jpg, чтобы убедиться, что снимок осмысленный.")