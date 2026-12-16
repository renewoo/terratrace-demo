import os
import shutil
import time
import warnings
from getpass import getpass

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import shapely
from rasterio.io import MemoryFile
from shapely.geometry import LineString

GEOJSON = "analyzed_segments.geojson"
ROADS_FILE = "roads.geojson"
METRIC_CRS = 32640
HIGHWAYS = "track|unclassified|service|tertiary|secondary|primary|residential"
OVERPASS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]
TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
PROCESS_URL = "https://sh.dataspace.copernicus.eu/api/v1/process"
RES_M = 60
TILE_PX = 2400

gdf = gpd.read_file(GEOJSON).to_crs(4326)
minx, miny, maxx, maxy = gdf.total_bounds
METRIC_CRS = gdf.estimate_utm_crs().to_epsg()
segs_m = gdf.to_crs(METRIC_CRS)
shutil.copy(GEOJSON, GEOJSON.replace(".geojson", "_backup_threats.geojson"))

# ======================= 1. ДОРОГИ И ПРОСЕКИ =======================
def download_roads():
    query = (f'[out:json][timeout:180];way["highway"~"^({HIGHWAYS})$"]'
             f'({miny},{minx},{maxy},{maxx});out geom;')
    for url in OVERPASS:
        try:
            print("Overpass:", url)
            r = requests.post(url, data={"data": query}, timeout=240)
            if r.status_code == 200:
                rows = []
                for el in r.json().get("elements", []):
                    geom = el.get("geometry")
                    if el.get("type") == "way" and geom and len(geom) >= 2:
                        rows.append({"highway": el.get("tags", {}).get("highway", ""),
                                     "geometry": LineString([(p["lon"], p["lat"]) for p in geom])})
                return gpd.GeoDataFrame(rows, crs=4326)
            print("  статус", r.status_code, "- пробую следующий сервер")
        except Exception as e:
            print("  ошибка:", e)
    raise SystemExit("Не удалось скачать дороги ни с одного сервера.")


if os.path.exists(ROADS_FILE):
    roads = gpd.read_file(ROADS_FILE)
    print(f"Дороги из кэша {ROADS_FILE}: {len(roads)}")
else:
    roads = download_roads()
    roads.to_file(ROADS_FILE, driver="GeoJSON")
    print(f"Скачано дорог: {len(roads)}")

roads_m = roads.to_crs(METRIC_CRS)
nearest = gpd.sjoin_nearest(segs_m[["geometry"]], roads_m[["highway", "geometry"]],
                            how="left", distance_col="dist_to_road_m")
nearest = nearest[~nearest.index.duplicated(keep="first")]
gdf["dist_to_road_m"] = nearest["dist_to_road_m"].round(1).reindex(gdf.index).values
gdf["nearest_road_type"] = nearest["highway"].reindex(gdf.index).values
cross = gpd.sjoin(segs_m[["geometry"]], roads_m[["geometry"]], how="inner", predicate="intersects")
gdf["road_crossings"] = cross.groupby(level=0).size().reindex(gdf.index).fillna(0).astype(int).values
print("Сегментов с пересечением дорог:", int((gdf["road_crossings"] > 0).sum()))

gdf.to_file(GEOJSON, driver="GeoJSON")
print("ДОРОГИ ЗАПИСАНЫ в", GEOJSON)
print("Рельеф и уклон считает 6_hydrology.py (открытая ЦМР, без ключей). Здесь шаг завершён.")
raise SystemExit(0)

# ======================= 2. РЕЛЬЕФ (Copernicus DEM) =======================
print("\nТеперь рельеф. Нужны ключи Copernicus (Client ID и Secret).")
client_id = os.environ.get("CDSE_ID") or input("Client ID: ").strip()
client_secret = os.environ.get("CDSE_SECRET") or getpass("Client Secret (ввод скрыт): ").strip()

EVAL_DEM = """
//VERSION=3
function setup() {
  return { input: ["DEM"], output: { bands: 1, sampleType: "FLOAT32" } };
}
function evaluatePixel(s) { return [s.DEM]; }
"""

mid_lat = (miny + maxy) / 2
m_lon = 111320 * np.cos(np.radians(mid_lat))
m_lat = 111320
W = int((maxx - minx) * m_lon / RES_M)
H = int((maxy - miny) * m_lat / RES_M)
nx, ny = int(np.ceil(W / TILE_PX)), int(np.ceil(H / TILE_PX))
print(f"Растр {W} x {H} px, плиток: {nx} x {ny}")

_token = {"value": None, "time": 0.0}


def auth_headers():
    if _token["value"] is None or time.time() - _token["time"] > 240:
        try:
            tr = requests.post(TOKEN_URL, data={"grant_type": "client_credentials",
                                                "client_id": client_id, "client_secret": client_secret}, timeout=60)
        except requests.RequestException as e:
            raise SystemExit(f"Нет связи с Copernicus: {e}")
        if tr.status_code != 200:
            raise SystemExit(f"Токен не получен ({tr.status_code}): {tr.text[:300]}")
        _token["value"], _token["time"] = tr.json()["access_token"], time.time()
    return {"Authorization": f"Bearer {_token['value']}"}


def fetch_tile(bbox, w, h):
    body = {
        "input": {"bounds": {"bbox": list(bbox),
                             "properties": {"crs": "http://www.opengis.net/def/crs/EPSG/0/4326"}},
                  "data": [{"type": "dem", "dataFilter": {"demInstance": "COPERNICUS_30"}}]},
        "output": {"width": w, "height": h,
                   "responses": [{"identifier": "default", "format": {"type": "image/tiff"}}]},
        "evalscript": EVAL_DEM,
    }
    r = requests.post(PROCESS_URL, headers=auth_headers(), json=body, timeout=300)
    if r.status_code != 200:
        raise SystemExit(f"Ошибка Process API ({r.status_code}): {r.text[:500]}")
    with MemoryFile(r.content) as mf, mf.open() as ds:
        return ds.read(1).astype("float32")


xs = np.linspace(0, W, nx + 1).astype(int)
ys = np.linspace(0, H, ny + 1).astype(int)
dem = np.full((H, W), np.nan, dtype="float32")
for j in range(ny):
    for i in range(nx):
        x0, x1, y0, y1 = xs[i], xs[i + 1], ys[j], ys[j + 1]
        bbox = (minx + (x0 / W) * (maxx - minx), maxy - (y1 / H) * (maxy - miny),
                minx + (x1 / W) * (maxx - minx), maxy - (y0 / H) * (maxy - miny))
        print(f" плитка {j * nx + i + 1}/{nx * ny} ...")
        dem[y0:y1, x0:x1] = fetch_tile(bbox, x1 - x0, y1 - y0)

dem[dem < -500] = np.nan


def box3(a):
    p = np.pad(a, 1, mode="edge")
    stack = [p[dy:dy + a.shape[0], dx:dx + a.shape[1]] for dy in range(3) for dx in range(3)]
    return np.nanmean(np.stack(stack), axis=0)


with warnings.catch_warnings():
    warnings.simplefilter("ignore", category=RuntimeWarning)
    dem_s = box3(dem)
dx_m = (maxx - minx) / W * m_lon
dy_m = (maxy - miny) / H * m_lat
gy, gx = np.gradient(dem_s, dy_m, dx_m)
slope = np.degrees(np.arctan(np.hypot(gx, gy)))
print(f"Высоты: {np.nanmin(dem):.0f}..{np.nanmax(dem):.0f} м, средний уклон района {np.nanmean(slope):.2f} град")

coords, idx = shapely.get_coordinates(gdf.geometry.values, return_index=True)
px = np.clip(np.round((coords[:, 0] - minx) / (maxx - minx) * (W - 1)).astype(int), 0, W - 1)
py = np.clip(np.round((maxy - coords[:, 1]) / (maxy - miny) * (H - 1)).astype(int), 0, H - 1)
tbl = pd.DataFrame({"i": idx, "z": dem_s[py, px], "s": slope[py, px]})
agg = tbl.groupby("i").agg(elevation_m=("z", "mean"), slope_deg=("s", "mean"), slope_max_deg=("s", "max"))
agg = agg.reindex(range(len(gdf)))

gdf["elevation_m"] = agg["elevation_m"].round(1).values
gdf["slope_deg"] = agg["slope_deg"].round(2).values
gdf["slope_max_deg"] = agg["slope_max_deg"].round(2).values
gdf.to_file(GEOJSON, driver="GeoJSON")
print(f"\nГОТОВО. Рельеф записан для {int(gdf['slope_deg'].notna().sum())} из {len(gdf)} сегментов.")