"""
import_ndwi_tiff.py — запасной ручной путь для спутникового слоя (если Python не достучался до Copernicus).

Вы скачиваете снимок вручную из Copernicus Browser (GeoTIFF с каналами B03, B04, B08 и, если есть, SCL),
а этот скрипт считает NDWI/NDVI и записывает их в сегменты территории так же, как 2b_sentinel_cdse.py.

Запуск (из папки проекта):
    python import_ndwi_tiff.py usinsk "C:\\путь\\к\\файлу.tiff"
Имя территории: komi (основная) или имя папки в regions, например perm, usinsk.
"""
import shutil
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from pyproj import Transformer

if len(sys.argv) < 3:
    raise SystemExit('Запуск: python import_ndwi_tiff.py ИМЯ_ТЕРРИТОРИИ "ПУТЬ_К_TIFF"')
name, tif = sys.argv[1], Path(sys.argv[2])
geo = Path("analyzed_segments.geojson") if name == "komi" else Path("regions") / name / "analyzed_segments.geojson"
for p in (geo, tif):
    if not p.exists():
        raise SystemExit(f"Не найден файл: {p}")

gdf = gpd.read_file(geo).to_crs(4326)

with rasterio.open(tif) as ds:
    arr = ds.read().astype("float64")
    tr, crs, nodata = ds.transform, ds.crs, ds.nodata
nb, h, w = arr.shape
print(f"Файл: {tif.name}, каналов: {nb}, размер: {w} x {h} px, система координат: {crs}")
if nb not in (3, 4):
    raise SystemExit("Ожидаю 3 канала (B03, B04, B08) или 4 (плюс SCL или маска данных). "
                     "В Copernicus Browser отметьте именно эти каналы и скачайте заново.")
if nodata is not None:
    arr[arr == nodata] = np.nan
if np.nanmax(arr[2]) > 5:                      # значения 0..10000 вместо 0..1
    arr[:3] /= 10000.0
b03, b04, b08 = arr[0], arr[1], arr[2]
print(f"Проверка каналов: B03 от {np.nanmin(b03):.3f} до {np.nanmax(b03):.3f}; "
      f"B08 от {np.nanmin(b08):.3f} до {np.nanmax(b08):.3f} (ожидаю значения примерно 0..1)")

valid = np.isfinite(b03) & np.isfinite(b04) & np.isfinite(b08) & (b03 > 0) & (b08 > 0)
if nb == 4:
    extra = arr[3]
    vals = np.unique(extra[np.isfinite(extra)])
    if len(vals) and vals.max() <= 1:           # это маска данных 0/1, а не классификация облаков
        valid &= (extra == 1) & (b03 < 0.25)
        print("Четвёртый канал распознан как маска данных; очень яркие пиксели (облака) отброшены.")
    else:
        valid &= ~np.isin(extra, [0, 1, 3, 8, 9, 10, 11])
        print("Четвёртый канал распознан как SCL; облака, тени, вода-ошибки и снег отброшены.")
else:
    valid &= (b03 < 0.25)
    print("Облачной маски нет: очень яркие пиксели (облака) отброшены по яркости. Берите снимок почти без облаков.")

ndwi = (b03 - b08) / (b03 + b08 + 1e-6)
ndvi = (b08 - b04) / (b08 + b04 + 1e-6)
ndwi[~valid] = np.nan
ndvi[~valid] = np.nan
share = 100 * float(valid.mean())
print(f"Годных пикселей: {share:.0f}%")
if share < 5:
    raise SystemExit("Почти все пиксели негодные (облака или нет данных). Выберите другую дату.")

utm = gdf.estimate_utm_crs()
cent = gpd.GeoSeries(gdf.to_crs(utm).geometry.centroid, crs=utm).to_crs(4326)
xs, ys = Transformer.from_crs(4326, crs, always_xy=True).transform(cent.x.values, cent.y.values)
res_m = abs(tr.a) * 111320 * np.cos(np.radians(cent.y.mean())) if crs.is_geographic else abs(tr.a)
rad = int(max(3, round(500 / res_m)))           # усредняем по окрестности около 500 м, как в 2b
print(f"Размер пикселя около {res_m:.0f} м, окно усреднения ±{rad} px")
inv = ~tr


def sample(grid):
    out = []
    for x, y in zip(xs, ys):
        col, row = inv * (x, y)
        r, c = int(np.floor(row)), int(np.floor(col))
        if r < 0 or c < 0 or r >= h or c >= w:
            out.append(None)
            continue
        patch = grid[max(r - rad, 0):r + rad + 1, max(c - rad, 0):c + rad + 1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            v = np.nanmean(patch)
        out.append(None if np.isnan(v) else round(float(v), 4))
    return out


shutil.copy(geo, geo.with_name(geo.stem + "_backup_before_tiff.geojson"))
gdf["satellite_ndwi"] = sample(ndwi)
gdf["satellite_ndvi"] = sample(ndvi)
gdf["satellite_date"] = "ручная выгрузка из Copernicus Browser"
gdf["satellite_scene"] = "Sentinel-2 L2A (Copernicus Browser)"
gdf.to_file(geo, driver="GeoJSON")
missing = int(gdf["satellite_ndwi"].isna().sum())
print(f"\nГОТОВО. Индексы посчитаны для {len(gdf) - missing} из {len(gdf)} сегментов (без данных: {missing}).")
