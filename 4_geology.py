"""
4_geology.py — геологический слой TerraTrace.

Добавляет в analyzed_segments.geojson колонки:
  soil_ph, soil_clay_pct, soil_soc_g_kg, soil_corrosivity  — грунт (SoilGrids, скачивается автоматически)
  permafrost_prob   — вероятность многолетней мерзлоты 0..1   (нужен файл в папке geology/)
  landslide_index   — оползневая опасность 0..1               (нужен файл в папке geology/)
  karst_index       — карст 0..1                              (нужен файл в папке geology/)
  lithology_class, lithology_risk — породы и их чувствительность (нужен файл в папке geology/)

Если файла для слоя нет, слой пропускается (в колонке будет «нет данных»), остальное работает.

Имена файлов в папке geology/ (расширение любое из указанных):
  permafrost*.tif                     — Obu et al. 2018, Permafrost Probability (PERPROB)
  landslide*.tif                      — карта оползневой опасности (например NASA LHASA)
  любой .shp с WOKAM или karst в имени — полигоны карста (папки внутри geology/ можно не разбирать)
  lithology*.geojson / .shp / .gpkg   — полигоны геологии (GLiM или карта ВСЕГЕИ)
"""
import os
import shutil
import warnings
from pathlib import Path

# --- Починка для Windows с русскими буквами в имени пользователя: делаем копию файла сертификатов
# --- в рабочей папке (латинский путь) и сообщаем о ней библиотекам ДО их загрузки.
try:
    import certifi
    _ca_path = Path("cacert.pem").resolve()
    if not _ca_path.exists():
        shutil.copy(certifi.where(), _ca_path)
    for _name in ("CURL_CA_BUNDLE", "SSL_CERT_FILE", "GDAL_CURL_CA_BUNDLE", "GDAL_HTTP_CAINFO"):
        os.environ[_name] = str(_ca_path)
except Exception as _e:
    print("не удалось подготовить файл сертификатов:", _e)

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer

GEOJSON = "analyzed_segments.geojson"
GEO_DIR = Path(os.environ.get("TERRATRACE_GEO", "geology"))
IGH = "+proj=igh +lat_0=0 +lon_0=0 +datum=WGS84 +units=m +no_defs"
SOILGRIDS = "/vsicurl/https://files.isric.org/soilgrids/latest/data"
SOIL_DEPTH = "60-100cm"        # глубина заложения трубы
LANDSLIDE_CLASSES = 5          # карта NASA: 5 классов (по описанию NASA от «очень низкой» до «очень высокой» опасности)
ALLOW_UNSAFE_SSL = False       # запасной вариант: если грунт всё равно не скачивается, поставьте True (отключает проверку сертификата)
LITHO_COLUMN = None            # имя колонки с породой в файле lithology*; None = определить автоматически

GDAL_ENV = dict(GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="2",
                GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".vrt,.tif,.tiff")
if ALLOW_UNSAFE_SSL:
    GDAL_ENV["GDAL_HTTP_UNSAFESSL"] = "YES"
for _name in ("CURL_CA_BUNDLE", "GDAL_CURL_CA_BUNDLE", "GDAL_HTTP_CAINFO"):
    if _name in os.environ:
        GDAL_ENV[_name] = os.environ[_name]


def find_files(patterns):
    """Ищет файлы в geology/ и во вложенных папках (после распаковки архива имена папок не важны)."""
    if not GEO_DIR.exists():
        return []
    found = []
    for pat in patterns:
        for h in sorted(GEO_DIR.rglob(pat)):
            if h not in found:
                found.append(h)
    return found


def find_file(patterns):
    hits = find_files(patterns)
    return hits[0] if hits else None


def sample_raster(path, lons, lats):
    """Значение растра в точках (lon, lat). Возвращает (значения, маска «точка внутри растра»)."""
    with rasterio.open(str(path)) as ds:
        crs = ds.crs if ds.crs else IGH
        xs, ys = Transformer.from_crs(4326, crs, always_xy=True).transform(np.asarray(lons), np.asarray(lats))
        pad = 3 * abs(ds.res[0])
        win = rasterio.windows.from_bounds(xs.min() - pad, ys.min() - pad, xs.max() + pad, ys.max() + pad,
                                           transform=ds.transform)
        win = win.round_offsets().round_lengths()
        win = win.intersection(rasterio.windows.Window(0, 0, ds.width, ds.height))
        data = ds.read(1, window=win, masked=True).astype("float64").filled(np.nan)
        wt = ds.window_transform(win)
    col = np.floor((xs - wt.c) / wt.a).astype(int)
    row = np.floor((ys - wt.f) / wt.e).astype(int)
    inside = (col >= 0) & (col < data.shape[1]) & (row >= 0) & (row < data.shape[0])
    out = np.full(len(xs), np.nan)
    out[inside] = data[row[inside], col[inside]]
    return out, inside


def clip01(x):
    return np.clip(x, 0, 1)


# ------------------------------------------------------------------ подготовка
gdf = gpd.read_file(GEOJSON).to_crs(4326)
shutil.copy(GEOJSON, GEOJSON.replace(".geojson", "_backup_geology.geojson"))
GEO_COLS = ["landslide_raw", "soil_ph", "soil_clay_pct", "soil_soc_g_kg", "soil_corrosivity", "permafrost_prob",
            "landslide_index", "karst_index", "lithology_class", "lithology_risk", "geology_sources"]
gdf = gdf.drop(columns=[c for c in GEO_COLS if c in gdf.columns])

metric = gdf.estimate_utm_crs()
cent_m = gpd.GeoSeries(gdf.to_crs(metric).geometry.centroid, crs=metric)
cent = cent_m.to_crs(4326)
lons, lats = cent.x.values, cent.y.values
sources = []

# ------------------------------------------------------------------ 1. грунт (SoilGrids)
print("1/5 Грунт: SoilGrids (pH, глина, органика), глубина", SOIL_DEPTH)
try:
    with rasterio.Env(**GDAL_ENV):
        vals = {}
        for var in ["phh2o", "clay", "soc"]:
            url = f"{SOILGRIDS}/{var}/{var}_{SOIL_DEPTH}_mean.vrt"
            vals[var], _ = sample_raster(url, lons, lats)
            print(f"   {var}: данные для {int(np.isfinite(vals[var]).sum())} из {len(gdf)} сегментов")
    ph, clay, soc = vals["phh2o"] / 10, vals["clay"] / 10, vals["soc"] / 10
    gdf["soil_ph"] = np.round(ph, 2)
    gdf["soil_clay_pct"] = np.round(clay, 1)
    gdf["soil_soc_g_kg"] = np.round(soc, 1)
    # Экспертный индекс: кислый грунт, глина (удерживает влагу), органика/торф — всё это усиливает коррозию
    gdf["soil_corrosivity"] = np.round(0.5 * clip01((6.5 - ph) / 2.5) + 0.25 * clip01(clay / 40)
                                       + 0.25 * clip01(soc / 120), 3)
    sources.append("грунт: ISRIC SoilGrids 250 м")
except Exception as e:
    print("   НЕ УДАЛОСЬ получить SoilGrids:", repr(e)[:300])
    print("   Проверьте интернет. Слой грунта пропущен.")

# ------------------------------------------------------------------ 2. мерзлота
print("2/5 Мерзлота")
f = find_file(["permafrost*.tif", "permafrost*.tiff", "*PERPROB*.tif", "*PERPROB*.tiff"])
if f:
    v, inside = sample_raster(f, lons, lats)
    if np.nanmax(v) > 1.5:
        v = v / 100.0
    v = np.where(inside & ~np.isfinite(v), 0.0, v)      # внутри карты, но без значения = мерзлоты нет
    gdf["permafrost_prob"] = np.round(clip01(v), 3)
    sources.append("мерзлота: " + f.name)
    print(f"   {f.name}: данные для {int(np.isfinite(v).sum())} сегментов, макс. вероятность {np.nanmax(v):.2f}")
else:
    print("   файл geology/permafrost*.tif не найден: слой пропущен")

# ------------------------------------------------------------------ 3. оползни
print("3/5 Оползневая опасность")
f = find_file(["landslide*.tif", "landslide*.tiff"])
if f:
    v, _ = sample_raster(f, lons, lats)
    v = np.where(v == 0, np.nan, v)          # 0 в карте NASA = «нет данных», классы идут от 1 до 5
    if not np.isfinite(v).any():
        print("   у карты нет значений в точках сегментов (вне карты или везде 0 = нет данных): слой пропущен")
    else:
        vmin, vmax = np.nanmin(v), np.nanmax(v)
        classes, counts = np.unique(v[np.isfinite(v)], return_counts=True)
        print("   классы в точках сегментов (класс: число сегментов):",
              ", ".join(f"{c:g}: {n}" for c, n in zip(classes, counts)))
        print(f"   сегментов без данных (0 или вне карты): {int((~np.isfinite(v)).sum())} из {len(v)}")
        gdf["landslide_raw"] = np.round(v, 3)
        is_class = bool(np.all(np.isclose(classes, np.round(classes))) and vmin >= 1 and vmax <= LANDSLIDE_CLASSES)
        if is_class:
            idx = (v - 1) / (LANDSLIDE_CLASSES - 1)       # класс 1 -> 0, класс 5 -> 1
            print("   Принято: классы 1..5, где 1 = очень низкая, 5 = очень высокая (ПРОВЕРЬТЕ по легенде источника).")
        elif vmin >= 0 and vmax <= 1.0:
            idx = v
        else:
            idx = None
            print("   Значения не похожи на классы 1..5. Слой в расчёт НЕ включён (сырые значения в landslide_raw).")
        if idx is not None:
            gdf["landslide_index"] = np.round(clip01(idx), 3)
            sources.append("оползни: " + f.name)
            print(f"   {f.name}: данные для {int(np.isfinite(idx).sum())} сегментов")
else:
    print("   файл geology/landslide*.tif не найден: слой пропущен")

# ------------------------------------------------------------------ 4. карст
print("4/5 Карст")
f = None
for cand in find_files(["karst*.geojson", "karst*.shp", "karst*.gpkg", "*karst*.shp", "*WOKAM*.shp", "*wokam*.shp"]):
    try:
        types = set(gpd.read_file(cand, rows=20).geometry.geom_type)    # нужны полигоны, а не точки/линии
    except Exception:
        continue
    if types and types <= {"Polygon", "MultiPolygon"}:
        f = cand
        break
if f:
    seg_m = gdf.to_crs(metric)
    # 1) вырезаем карст рядом с трассой ДО перевода в метры (в мировой карте тысячи полигонов, остальные не нужны,
    #    а их перевод в местную проекцию как раз и ломает геометрию)
    k = gpd.read_file(f).to_crs(4326)
    bx0, by0, bx1, by1 = gdf.total_bounds
    k = k.cx[bx0 - 0.7:bx1 + 0.7, by0 - 0.5:by1 + 0.5].copy().to_crs(metric)
    # 2) чиним «кривые» полигоны (самопересечения), из-за них раньше возникала ошибка TopologyException
    k["geometry"] = k.geometry.make_valid().buffer(0)
    k = k[~k.geometry.is_empty]
    if len(k) == 0:
        print("   рядом с трассой (в радиусе 50 км) полигонов карста нет: слой даёт 0 для всех сегментов")
        gdf["karst_index"] = 0.0
        d = np.full(len(gdf), np.inf)
    else:
        # расстояние от каждого сегмента до ближайшего полигона карста (0 = сегмент внутри карста)
        j = gpd.sjoin_nearest(seg_m[["geometry"]], k[["geometry"]], how="left", distance_col="d")
        j = j[~j.index.duplicated(keep="first")].reindex(seg_m.index)
        d = j["d"].fillna(np.inf).values
        gdf["karst_index"] = np.round(np.where(d <= 0, 1.0, clip01(1 - d / 2000)), 3)   # 1 внутри, 0 дальше 2 км
    print(f"   {f.name}: сегментов внутри карста {int((d <= 0).sum())}")
    sources.append("карст: " + f.name)
else:
    print("   файл geology/karst*.geojson|shp не найден: слой пропущен")

# ------------------------------------------------------------------ 5. литология
print("5/5 Литология")
GLIM = {"ev": 1.0, "sc": 0.7, "su": 0.6, "ss": 0.4, "sm": 0.4, "mt": 0.2, "py": 0.3,
        "va": 0.2, "vb": 0.2, "vi": 0.2, "pa": 0.1, "pb": 0.1, "pi": 0.1, "wb": 0.3, "ig": 0.3}


def litho_risk(text):
    t = str(text).lower().strip()
    if t in GLIM:
        return GLIM[t]
    if any(w in t for w in ["соль", "галит", "гипс", "ангидрит", "эвапорит", "evaporit"]):
        return 1.0
    if any(w in t for w in ["известн", "доломит", "карбонат", "мел", "carbonate", "limestone"]):
        return 0.7
    if any(w in t for w in ["песок", "пески", "глин", "суглин", "торф", "аллюв", "делюв", "unconsolidated"]):
        return 0.6
    return 0.3


f = find_file(["lithology*.geojson", "lithology*.shp", "lithology*.gpkg"])
if f:
    lt = gpd.read_file(f).to_crs(metric)
    col = LITHO_COLUMN
    if col is None:
        for c in ["xx", "litho", "lithology", "descript", "name", "NAME"]:
            if c in lt.columns:
                col = c
                break
        if col is None:
            text_cols = [c for c in lt.columns if c != "geometry" and lt[c].dtype == object]
            col = text_cols[0] if text_cols else None
    if col is None:
        print("   не нашла колонку с названием породы. Укажите её в LITHO_COLUMN в начале файла.")
    else:
        pts = gpd.GeoDataFrame({"i": range(len(gdf))}, geometry=cent_m.values, crs=metric)
        j = gpd.sjoin(pts, lt[[col, "geometry"]], how="left", predicate="within")
        j = j[~j["i"].duplicated(keep="first")].set_index("i").reindex(range(len(gdf)))
        gdf["lithology_class"] = j[col].astype("object").where(j[col].notna(), None).values
        gdf["lithology_risk"] = [litho_risk(x) if x is not None and pd.notna(x) else np.nan
                                 for x in gdf["lithology_class"]]
        sources.append(f"литология: {f.name} (колонка {col})")
        print(f"   {f.name}: колонка «{col}», данные для {int(gdf['lithology_risk'].notna().sum())} сегментов")
else:
    print("   файл geology/lithology*.geojson|shp не найден: слой пропущен")

# ------------------------------------------------------------------ запись
gdf["geology_sources"] = "; ".join(sources) if sources else "нет"
gdf.to_file(GEOJSON, driver="GeoJSON")
print("\nГОТОВО. Подключённые геологические слои:", "; ".join(sources) if sources else "нет")
print("Запустите: python -m streamlit run app.py")

