"""
0_download_osm.py — скачивает из OpenStreetMap данные для новой территории:
трубопроводы, реки, болота и дороги. Результат кладётся в папку regions/<название>/.

Запуск (из папки проекта):
  python 0_download_osm.py perm          скачать всё для территории
  python 0_download_osm.py perm scan     только посмотреть, есть ли трубы и где (быстро, ничего не сохраняет)

Список территорий (границы в градусах: юг, запад, север, восток) задан в REGIONS ниже, можно добавлять свои.
Скрипт можно прерывать и запускать снова: уже скачанные куски лежат в папке _cache и повторно не качаются.

Важно: OpenStreetMap — открытая карта, трубопроводы там нанесены не везде и не полностью.
Это данные для прототипа, а не проектная документация оператора.
"""
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import requests

REGIONS = {
    "perm": (57.4, 55.0, 59.0, 57.8),         # Пермь и окрестности
    "perm_wide": (56.5, 54.0, 60.0, 58.5),    # весь центр и юг Пермского края (для просмотра, где есть трубы)
    "usinsk": (65.5, 55.5, 67.3, 60.0),       # Усинск, Харьяга (север Коми, граница с НАО)
    "khmao_west": (61.0, 60.0, 62.5, 64.0),   # запад Югры (ХМАО)
}
OVERPASS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]
EXCLUDE_SUBSTANCES = {"water", "hot_water", "heat", "sewage", "steam", "wastewater", "drain"}   # не нефтегаз
HIGHWAYS = "track|unclassified|service|tertiary|secondary|primary|residential"
PIPE_STEP = 1.0    # градусов: размер куска при поиске труб
TILE = 0.5         # градусов: размер куска для рек, болот и дорог
RING = 1           # сколько соседних кусков брать вокруг труб (разлив может уйти за пределы коридора)


def run_query(query, cache_file):
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))
    for _ in range(2):
        for url in OVERPASS:
            try:
                r = requests.post(url, data={"data": query}, timeout=300)
            except Exception as e:
                print("   ошибка связи:", str(e)[:100])
                time.sleep(3)
                continue
            if r.status_code == 200:
                els = r.json().get("elements", [])
                cache_file.write_text(json.dumps(els), encoding="utf-8")
                time.sleep(1.5)
                return els
            print(f"   {url}: статус {r.status_code}, пробую другой сервер")
            time.sleep(5)
    raise SystemExit("Серверы OpenStreetMap сейчас не отвечают. Подождите 5–10 минут и запустите команду снова: "
                     "уже скачанное сохранено.")


def boxes(s, w, n, e, step):
    out, la = [], s
    while la < n - 1e-9:
        lo = w
        while lo < e - 1e-9:
            out.append((round(la, 4), round(lo, 4), round(min(la + step, n), 4), round(min(lo + step, e), 4)))
            lo += step
        la += step
    return out


def collect(layer, tiles, body, cache_dir):
    """Скачивает слой по списку кусков. body — шаблон запроса с {bb} на месте рамки."""
    seen, out = set(), []
    for k, (s, w, n, e) in enumerate(tiles):
        query = f"[out:json][timeout:240];({body.format(bb=f'({s},{w},{n},{e})')});out geom;"
        print(f"   {layer}: кусок {k + 1}/{len(tiles)}")
        for el in run_query(query, cache_dir / f"{layer}_{s}_{w}.json"):
            key = (el.get("type"), el.get("id"))
            if key not in seen:
                seen.add(key)
                out.append(el)
    return out


def main():
    import geopandas as gpd
    from shapely.geometry import LineString, Polygon
    from shapely.ops import polygonize, unary_union

    if len(sys.argv) < 2 or sys.argv[1] not in REGIONS:
        print("Укажите территорию. Доступны:", ", ".join(REGIONS))
        print("Пример: python 0_download_osm.py perm")
        return
    name = sys.argv[1]
    scan = len(sys.argv) > 2 and sys.argv[2] == "scan"
    s, w, n, e = REGIONS[name]
    out_dir = Path(__file__).resolve().parent / "regions" / name
    cache = out_dir / "_cache"
    cache.mkdir(parents=True, exist_ok=True)

    def pts(geom):
        return [(p["lon"], p["lat"]) for p in geom]

    def lines(elements, tags):
        rows = []
        for el in elements:
            g = el.get("geometry", [])
            if el.get("type") != "way" or len(g) < 2:
                continue
            t = el.get("tags", {})
            row = {k: t.get(k, "") for k in tags}
            row["osm_id"] = el["id"]
            row["geometry"] = LineString(pts(g))
            rows.append(row)
        return rows

    def save(rows, path, columns):
        if rows:
            gpd.GeoDataFrame(rows, geometry="geometry", crs=4326).to_file(path, driver="GeoJSON")
        else:
            Path(path).write_text(json.dumps({"type": "FeatureCollection", "features": []}), encoding="utf-8")

    # ---- 1. трубопроводы
    print(f"1/4 Трубопроводы ({name})")
    els = collect("pipes", boxes(s, w, n, e, PIPE_STEP), 'way["man_made"="pipeline"]{bb};', cache)
    all_rows = lines(els, ["name", "substance", "location", "operator"])
    print(f"   всего линий труб в OpenStreetMap в этой рамке: {len(all_rows)}")
    if all_rows:
        print("   по веществу:", dict(Counter((r["substance"] or "не указано") for r in all_rows)))
        lats = [p["lat"] for el in els for p in el.get("geometry", [])]
        lons = [p["lon"] for el in els for p in el.get("geometry", [])]
        print(f"   где: широта {min(lats):.2f}–{max(lats):.2f}, долгота {min(lons):.2f}–{max(lons):.2f}")
    if scan:
        print("Режим просмотра: дальше ничего не скачиваю.")
        return
    rows = []
    for r in all_rows:
        subs = {x.strip().lower() for x in r["substance"].split(";") if x.strip()}
        if subs and subs <= EXCLUDE_SUBSTANCES:
            continue
        rows.append(r)
    if not rows:
        print("   В этой рамке трубопроводов в OpenStreetMap не найдено. Сдвиньте границы в REGIONS и повторите.")
        return
    save(rows, out_dir / "pipelines.geojson", None)
    print(f"   найдено трубопроводов: {len(rows)}")

    # куски, где есть трубы, плюс соседние
    active = set()
    for el in els:
        for p in el.get("geometry", []):
            active.add((math.floor(p["lat"] / TILE), math.floor(p["lon"] / TILE)))
    ring = {(i + di, j + dj) for i, j in active for di in range(-RING, RING + 1) for dj in range(-RING, RING + 1)}
    tiles = [(round(i * TILE, 4), round(j * TILE, 4), round((i + 1) * TILE, 4), round((j + 1) * TILE, 4))
             for i, j in sorted(ring)]
    print(f"   кусков вокруг труб для рек, болот и дорог: {len(tiles)}")

    # ---- 2. реки
    print("2/4 Реки")
    els = collect("rivers", tiles, 'way["waterway"~"^(river|stream|canal)$"]{bb};', cache)
    save(lines(els, ["name", "waterway"]), out_dir / "rivers.geojson", None)
    print(f"   найдено водотоков: {len(els)}")

    # ---- 3. болота
    print("3/4 Болота")
    els = collect("wetlands", tiles, 'way["natural"="wetland"]{bb};relation["natural"="wetland"]{bb};', cache)
    polys = []
    for el in els:
        try:
            if el["type"] == "way":
                g = el.get("geometry", [])
                if len(g) >= 4 and g[0] == g[-1]:
                    polys.append(Polygon(pts(g)).buffer(0))
            elif el["type"] == "relation":
                outer = [LineString(pts(m["geometry"])) for m in el.get("members", [])
                         if m.get("type") == "way" and m.get("role") == "outer" and len(m.get("geometry", [])) >= 2]
                if outer:
                    polys.extend(list(polygonize(unary_union(outer))))
        except Exception:
            continue
    rows = [{"geometry": p} for p in polys if not p.is_empty]
    save(rows, out_dir / "wetlands.geojson", None)
    print(f"   найдено болот: {len(rows)}")

    # ---- 4. дороги и просеки
    print("4/4 Дороги и просеки")
    els = collect("roads", tiles, f'way["highway"~"^({HIGHWAYS})$"]{{bb}};', cache)
    save(lines(els, ["highway"]), out_dir / "roads.geojson", None)
    print(f"   найдено дорог: {len(els)}")

    print(f"\nГОТОВО. Файлы в папке regions/{name}/. Дальше: python run_region.py {name}")


if __name__ == "__main__":
    main()