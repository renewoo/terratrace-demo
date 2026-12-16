"""
prepare_lithology.py — подготовка литологии (горных пород) для TerraTrace.

Что делает:
  1. Ищет в папке geology/ распакованную базу GLiM (папка с названием *.gdb) или файл lithology*/glim*/limw*.
  2. Определяет район всех ваших трасс (Коми, Пермь, Усинск и любые добавленные) и вырезает только его
     (мировая карта огромная, нам нужен небольшой кусок).
  3. Сохраняет результат в geology/lithology_north.gpkg. Этот файл подхватывает 4_geology.py.

Ничего не удаляет и не меняет в ваших данных: только создаёт один новый файл.
Запуск (из папки проекта):  python prepare_lithology.py
Если в базе несколько слоёв и выбран не тот:  python prepare_lithology.py ИМЯ_СЛОЯ
"""
import sys
from pathlib import Path

import geopandas as gpd
import pyogrio
import shapely
from pyproj import CRS
from shapely.geometry import box

GEO_DIR = Path("geology")
OUT = GEO_DIR / "lithology_north.gpkg"
PAD = 0.7                      # запас вокруг трасс, градусы

# ------------------------------------------------------------------ 1. район всех трасс
files = [Path("analyzed_segments.geojson")] + sorted(Path("regions").glob("*/analyzed_segments.geojson"))
bounds = []
for p in files:
    if p.exists():
        b = gpd.read_file(p).to_crs(4326).total_bounds
        bounds.append(b)
        print(f"Территория {p}: долгота {b[0]:.2f}..{b[2]:.2f}, широта {b[1]:.2f}..{b[3]:.2f}")
if not bounds:
    raise SystemExit("Не нашла analyzed_segments.geojson. Запускайте скрипт из папки проекта.")
minx, miny = min(b[0] for b in bounds), min(b[1] for b in bounds)
maxx, maxy = max(b[2] for b in bounds), max(b[3] for b in bounds)
area = box(minx - PAD, miny - PAD, maxx + PAD, maxy + PAD)

# ------------------------------------------------------------------ 2. поиск базы GLiM
if not GEO_DIR.exists():
    raise SystemExit("Нет папки geology. Положите туда распакованную базу GLiM.")
cands = [p for p in GEO_DIR.rglob("*.gdb") if p.is_dir()]
for pat in ("lithology*.shp", "lithology*.gpkg", "*glim*.shp", "*glim*.gpkg", "*limw*.shp", "*limw*.gpkg"):
    cands += [p for p in GEO_DIR.rglob(pat) if p.resolve() != OUT.resolve()]
if not cands:
    raise SystemExit("Не нашла базу GLiM в папке geology. Распакуйте архив LiMW_GIS 2015.gdb.zip "
                     "в geology (должна появиться папка с названием, заканчивающимся на .gdb).")
src = cands[0]
print("\nИсточник:", src)

# ------------------------------------------------------------------ 3. выбор слоя
layers = [str(r[0]) for r in pyogrio.list_layers(str(src))]
print("Слои в базе:", layers)
wanted = sys.argv[1] if len(sys.argv) > 1 else None
best = None
for name in layers:
    if wanted and name != wanted:
        continue
    info = pyogrio.read_info(str(src), layer=name)
    gtype, n = str(info.get("geometry_type")), int(info.get("features") or 0)
    print(f"   слой «{name}»: {gtype}, объектов {n}")
    if "Polygon" in gtype and (best is None or n > best[1]):
        best = (name, n, info.get("crs"))
if best is None:
    raise SystemExit("Не нашла слой с полигонами. Пришлите мне список слоёв, который напечатан выше.")
layer, _, layer_crs = best
crs = CRS.from_user_input(layer_crs) if layer_crs else CRS.from_epsg(4326)
print(f"Беру слой «{layer}», система координат: {crs.name}")

# ------------------------------------------------------------------ 4. вырезаем район
dense = shapely.segmentize(area, 0.1)                       # чтобы рамка не «поплыла» при смене проекции
bbox = tuple(gpd.GeoSeries([dense], crs=4326).to_crs(crs).total_bounds)
print("Читаю только нужный район (это может занять несколько минут)...")
lit = gpd.read_file(src, layer=layer, bbox=bbox)
if len(lit) == 0:
    raise SystemExit("В вырезанном районе нет полигонов. Пришлите мне вывод этого скрипта целиком.")
lit = lit.to_crs(4326)
lit["geometry"] = lit.geometry.make_valid()

# ------------------------------------------------------------------ 5. колонка с классом породы
print("Колонки в слое:", [c for c in lit.columns if c != "geometry"])
xx_col = next((c for c in lit.columns if str(c).lower() == "xx"), None)
if xx_col is None:
    raise SystemExit("Не нашла колонку «xx» (класс породы GLiM). Пришлите мне список колонок, напечатанный выше.")
lit = lit.rename(columns={xx_col: "xx"})
lit["xx"] = lit["xx"].astype(str).str.strip().str.lower()
before = len(lit)
lit = lit[~lit["xx"].isin(["nd", "none", "nan", ""])]       # nd = «нет данных»: такие участки не должны выглядеть как порода
print(f"Полигонов в районе: {before}, без «нет данных»: {len(lit)}")
print("Классы пород в районе (код: число полигонов):", lit["xx"].value_counts().to_dict())

OUT.parent.mkdir(exist_ok=True)
lit[["xx", "geometry"]].to_file(OUT, driver="GPKG")
print(f"\nГОТОВО. Файл создан: {OUT}")
print("Дальше: python 4_geology.py, затем python run_region.py perm 4 и python run_region.py usinsk 4")
