"""
0b_download_overture.py — скачивает трубы, реки, болота и дороги для ЦЕЛОГО субъекта РФ (Коми, Пермский край)
из Overture Maps. Это та же OpenStreetMap (с теми же тегами), только выложенная одним архивом на Amazon S3:
работает без Overpass, без ключей и без ограничений на размер территории.

Запуск (из папки проекта):
  python 0b_download_overture.py komi          вся Республика Коми
  python 0b_download_overture.py perm          весь Пермский край
  python 0b_download_overture.py komi scan     только посчитать трубы по веществу, ничего не сохранять

Результат: папка build/<название>_full/ с файлами boundary.geojson, pipelines.geojson, rivers.geojson,
wetlands.geojson, roads.geojson. Дальше: python build_full_region.py <название> (считает все слои
и добавляет новые участки к уже существующим).

Что берётся:
  - трубы внутри границы субъекта, кроме воды, тепла, канализации и газа (у газа нет нефтяного разлива,
    а газовых труб в 6 раз больше, чем нефтяных: сайт стал бы тяжёлым). Газ можно включить флагом --with-gas;
  - участки труб, которые уже есть в демо (Коми, Пермь, Усинск), вырезаются: старые сегменты, их номера
    и посчитанные слои не меняются;
  - реки, болота и дороги только в квадратах 0,5° вокруг новых труб и в соседних квадратах.

Нужно: pip install pyarrow (вместе с requirements-build.txt). Интернет до *.amazonaws.com.
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.fs as pafs
import shapely

ROOT = Path(__file__).resolve().parent
RELEASE = "2026-12-16.0"     # выпуск Overture Maps (новые выходят раз в месяц: https://docs.overturemaps.org/release/latest/)
BUCKET = f"overturemaps-us-west-2/release/{RELEASE}"
SUBJECTS = {"komi": "RU-KO", "perm": "RU-PER"}   # код субъекта ISO 3166-2
EXCLUDE = {"water", "hot_water", "heat", "sewage", "steam", "wastewater", "drain", "smoke"}
WATER_NAMES = r"водопровод|водовод|канализ|теплотрасс|теплосет"   # вещество не указано, но по названию это вода/тепло
GAS = {"gas", "natural_gas", "lpg", "methane"}
HIGHWAYS = {"track", "unclassified", "service", "tertiary", "secondary", "primary", "residential"}
TILE, RING = 0.5, 1          # градусов: квадраты вокруг труб для рек, болот и дорог
COVERED_M = 100              # участок трубы ближе этого к существующему сегменту считается уже посчитанным
MIN_PIECE_M = 300            # обрывки новых труб короче этого отбрасываются
METRIC = 32640               # UTM 40N, как в 1_geo_analysis.py


def s3():
    return pafs.S3FileSystem(anonymous=True, region="us-west-2")


def read(theme, bbox, columns, extra=None):
    """Читает слой Overture в рамке bbox = (запад, юг, восток, север). Возвращает GeoDataFrame."""
    w, s, e, n = bbox
    f = ((pc.field("bbox", "xmin") < e) & (pc.field("bbox", "xmax") > w)
         & (pc.field("bbox", "ymin") < n) & (pc.field("bbox", "ymax") > s))
    if extra is not None:
        f = f & extra
    d = ds.dataset(f"{BUCKET}/{theme}", filesystem=s3(), format="parquet")
    t = d.to_table(filter=f, columns=columns + ["geometry"])
    geom = shapely.from_wkb(t.column("geometry").to_numpy(zero_copy_only=False))
    df = t.drop(["geometry"]).to_pandas()
    return gpd.GeoDataFrame(df, geometry=geom, crs=4326)


def tags(x):
    return dict(x) if x is not None else {}


def save(gdf, path):
    if len(gdf):
        gdf.to_file(path, driver="GeoJSON")
    else:
        Path(path).write_text(json.dumps({"type": "FeatureCollection", "features": []}), encoding="utf-8")


def existing_segments():
    files = [ROOT / "analyzed_segments.geojson"] + sorted((ROOT / "regions").glob("*/analyzed_segments.geojson"))
    parts = [gpd.read_file(p)[["geometry"]].to_crs(METRIC) for p in files if p.exists()]
    return pd.concat(parts, ignore_index=True) if parts else None


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args or args[0] not in SUBJECTS:
        print("Укажите территорию:", ", ".join(SUBJECTS), "  пример: python 0b_download_overture.py komi")
        return
    name, scan, with_gas = args[0], "scan" in args[1:], "--with-gas" in sys.argv
    out = ROOT / "build" / f"{name}_full"
    out.mkdir(parents=True, exist_ok=True)

    print(f"0/4 Граница субъекта {SUBJECTS[name]}")
    b = read("theme=divisions/type=division_area", (-180, -90, 180, 90), ["region", "subtype"],
             (pc.field("region") == SUBJECTS[name]) & (pc.field("subtype") == "region"))
    border = shapely.union_all(b.geometry.values)
    save(gpd.GeoDataFrame({"region": [SUBJECTS[name]]}, geometry=[border], crs=4326), out / "boundary.geojson")

    print("1/4 Трубопроводы")
    p = read("theme=base/type=infrastructure", border.bounds, ["id", "source_tags", "names", "sources"],
             pc.field("class") == "pipeline")
    p = p[p.intersects(border)].copy()
    p["geometry"] = p.intersection(border)
    t = [tags(x) for x in p["source_tags"]]
    p["substance"] = [x.get("substance", "") for x in t]
    p["location"] = [x.get("location", "") for x in t]
    p["operator"] = [x.get("operator", "") for x in t]
    p["name"] = [(n or {}).get("primary") or x.get("name", "") for n, x in zip(p["names"], t)]
    p["osm_id"] = [(src[0] or {}).get("record_id", "") if src is not None and len(src) else "" for src in p["sources"]]
    p = p.explode(index_parts=False)
    p = p[p.geom_type == "LineString"]
    km = p.to_crs(METRIC).length / 1000
    print(f"   линий труб в границе: {len(p)}, км по веществу:",
          {k or "не указано": round(v) for k, v in km.groupby(p["substance"]).sum().sort_values(ascending=False).items()})

    def keep(raw):
        subs = {x.strip().lower() for x in str(raw).split(";") if x.strip()}
        if subs and subs <= EXCLUDE:
            return False
        if subs and subs <= GAS and not with_gas:
            return False
        return True

    water_name = p["name"].fillna("").str.lower().str.contains(WATER_NAMES)
    p = p[[keep(x) for x in p["substance"]] & ~water_name.values]
    print(f"   оставлено (без воды, тепла{'' if with_gas else ' и газа'}): {len(p)} линий, "
          f"{p.to_crs(METRIC).length.sum() / 1000:.0f} км")

    old = existing_segments()
    pm = p[["name", "substance", "location", "operator", "osm_id", "geometry"]].to_crs(METRIC)
    if old is not None:
        covered = shapely.union_all(old.buffer(COVERED_M).values)
        before = pm.length.sum() / 1000
        pm["geometry"] = pm.difference(covered)
        pm = pm[~pm.is_empty].explode(index_parts=False)
        pm = pm[pm.geom_type == "LineString"]
        pm = pm[pm.length >= MIN_PIECE_M]
        print(f"   уже есть в демо: {before - pm.length.sum() / 1000:.0f} км; новых: {pm.length.sum() / 1000:.0f} км, "
              f"по веществу: {dict(Counter(x or 'не указано' for x in pm['substance']))}")
    if scan:
        print("Режим просмотра: дальше ничего не скачиваю.")
        return
    if pm.empty:
        print("Новых труб не найдено.")
        return
    pipes = pm.to_crs(4326)
    save(pipes, out / "pipelines.geojson")

    # квадраты вокруг труб (как в 0_download_osm.py)
    active = set()
    for g in pipes.geometry:
        for lon, lat in np.asarray(g.coords)[:, :2]:
            active.add((math.floor(lat / TILE), math.floor(lon / TILE)))
    ring = {(i + di, j + dj) for i, j in active for di in range(-RING, RING + 1) for dj in range(-RING, RING + 1)}
    area = shapely.union_all([shapely.box(j * TILE, i * TILE, (j + 1) * TILE, (i + 1) * TILE) for i, j in ring])
    shapely.prepare(area)
    print(f"   квадратов {TILE}° вокруг труб: {len(ring)}")

    def within_area(g):
        return g[shapely.intersects(area, g.geometry.values)]

    print("2/4 Реки")
    r = read("theme=base/type=water", area.bounds, ["subtype", "class", "names"],
             pc.field("subtype").isin(["river", "stream", "canal"]))
    r = within_area(r[r["class"].isin(["river", "stream", "canal"]) & r.geom_type.isin(["LineString", "MultiLineString"])])
    r = gpd.GeoDataFrame({"name": [(n or {}).get("primary") or "" for n in r["names"]], "waterway": r["class"].values},
                         geometry=r.geometry.values, crs=4326)
    save(r, out / "rivers.geojson")
    print(f"   водотоков: {len(r)}")

    print("3/4 Болота")
    w = read("theme=base/type=land", area.bounds, ["subtype"], pc.field("subtype") == "wetland")
    w = within_area(w[w.geom_type.isin(["Polygon", "MultiPolygon"])])
    save(gpd.GeoDataFrame(geometry=w.geometry.values, crs=4326), out / "wetlands.geojson")
    print(f"   болот: {len(w)}")

    print("4/4 Дороги и просеки")
    d = read("theme=transportation/type=segment", area.bounds, ["subtype", "class"],
             (pc.field("subtype") == "road") & pc.field("class").isin(sorted(HIGHWAYS)))
    d = within_area(d)
    save(gpd.GeoDataFrame({"highway": d["class"].values}, geometry=d.geometry.values, crs=4326), out / "roads.geojson")
    print(f"   дорог: {len(d)}")
    print(f"\nГОТОВО. Файлы в {out.relative_to(ROOT)}. Дальше: python build_full_region.py {name}")


if __name__ == "__main__":
    main()
