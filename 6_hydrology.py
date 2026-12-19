"""
6_hydrology.py — куда потечёт разлив нефти.

Идея: нефть из повреждённой трубы течёт вниз по рельефу. Для каждого сегмента мы по цифровой модели
рельефа (ЦМР, Copernicus DEM GLO-30, открытая копия на Amazon, ключи не нужны) строим путь
«по самому крутому спуску» и смотрим:
  - дойдёт ли поток до реки и сколько метров ему для этого нужно (flow_dist_m);
  - пройдёт ли он по болоту (flow_via_wetland): болото удерживает нефть и осложняет сбор.

Что записывается в analyzed_segments.geojson:
  flow_reaches_river  1 = поток дошёл до реки в пределах MAX_DIST_M, 0 = нет
  flow_dist_m         длина пути до реки (если не дошёл: MAX_DIST_M)
  flow_via_wetland    1 = путь проходит по болоту
И отдельный файл flow_paths.geojson с линиями пути (для показа на карте).

Это упрощённая модель: она не учитывает объём утечки, вязкость нефти, снег и лёд, канавы и насыпи.
Её задача — показать направление и приблизительную досягаемость, а не заменить инженерный расчёт.
"""
import heapq
import math
import shutil
import time
from pathlib import Path

import numpy as np

GEOJSON = "analyzed_segments.geojson"
RIVERS = "rivers.geojson"
WETLANDS = "wetlands.geojson"
DEM_CACHE = "dem_cache.npz"      # сюда сохраняется подготовленная ЦМР (в следующий раз скачивать не нужно)
DEM_TILES_DIR = Path("dem_tiles")  # сюда скачиваются плитки рельефа 1x1 градус
DEM_URL = "https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif"   # открытая копия Copernicus DEM, ключи не нужны
RES_M = 90            # шаг сетки, м (ЦМР 30 м сглаживаем: быстрее, для пути разлива этого достаточно)
MAX_CELLS = 2_500_000  # если сетка больше, шаг автоматически увеличивается
MAX_DIST_M = 5000      # дальше этого расстояния считаем, что до реки поток не дошёл
NEIGHBORS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def tile_name(lat, lon):
    """Имя плитки Copernicus DEM 1x1 градус по координатам её юго-западного угла."""
    return (f"Copernicus_DSM_COG_10_{'N' if lat >= 0 else 'S'}{abs(lat):02d}_00_"
            f"{'E' if lon >= 0 else 'W'}{abs(lon):03d}_00_DEM")


def flow_directions(dem):
    """
    Для каждой клетки находит клетку, в которую стекает вода (метод «заливки впадин», Priority-Flood).
    Возвращает список to[i]: индекс следующей клетки (самый крутой спуск), либо -1, если вода уходит за край карты.
    Впадины (болота, озёра) заполняются, поэтому у любой клетки есть путь вниз. Это упрощение.
    """
    H, W = dem.shape
    n = H * W
    z = dem.astype("float64").ravel().tolist()
    to = [-2] * n                       # -2 = ещё не обработана
    heap = []
    for c in range(W):                  # края карты — «выходы» воды
        for i in (c, (H - 1) * W + c):
            if to[i] == -2:
                to[i] = -1
                heap.append((z[i], i))
    for r in range(H):
        for i in (r * W, r * W + W - 1):
            if to[i] == -2:
                to[i] = -1
                heap.append((z[i], i))
    heapq.heapify(heap)
    push, pop = heapq.heappush, heapq.heappop
    eps = 1e-5
    while heap:
        zc, c = pop(heap)
        r, cc = divmod(c, W)
        for dr, dc in NEIGHBORS:
            r2, c2 = r + dr, cc + dc
            if 0 <= r2 < H and 0 <= c2 < W:
                j = r2 * W + c2
                if to[j] == -2:
                    to[j] = c
                    if z[j] <= zc:
                        z[j] = zc + eps   # плоские участки получают лёгкий уклон к выходу
                    push(heap, (z[j], j))
    # После заливки впадин у каждой клетки есть сосед ниже. Выбираем самый крутой спуск (так путь короче и естественнее).
    zf = np.array(z).reshape(H, W)
    idx = np.arange(n).reshape(H, W)
    pz = np.pad(zf, 1, constant_values=np.inf)
    pi = np.pad(idx, 1, constant_values=-1)
    best, steep = np.zeros((H, W)), np.full((H, W), -1, dtype=np.int64)
    for dr, dc in NEIGHBORS:
        drop = (zf - pz[1 + dr:1 + dr + H, 1 + dc:1 + dc + W]) / math.hypot(dr, dc)
        better = drop > best
        best = np.where(better, drop, best)
        steep = np.where(better, pi[1 + dr:1 + dr + H, 1 + dc:1 + dc + W], steep)
    to_arr = np.where((steep >= 0) & (np.array(to).reshape(H, W) != -1), steep, np.array(to).reshape(H, W))
    return to_arr.ravel().tolist()


def trace_path(to, start, W, river, wet, dx_m, dy_m, max_dist):
    """Идёт от клетки start вниз по течению. Возвращает (дошёл_до_реки, длина_м, шёл_по_болоту, клетки_пути)."""
    cur, dist, via_wet, path = start, 0.0, False, [start]
    while True:
        if river[cur]:
            return True, dist, via_wet, path
        if wet[cur]:
            via_wet = True
        nxt = to[cur]
        if nxt < 0:
            return False, max_dist, via_wet, path
        r1, c1 = divmod(cur, W)
        r2, c2 = divmod(nxt, W)
        dist += math.hypot((c2 - c1) * dx_m, (r2 - r1) * dy_m)
        if dist > max_dist:
            return False, max_dist, via_wet, path
        cur = nxt
        path.append(cur)


def blocks_of(gdf):
    """Делит сегменты на блоки 1x1 градус (по центру сегмента), если вся территория не помещается в одну сетку.
    Так считается целый субъект (Коми, Пермский край): у каждого блока своя ЦМР с нормальным шагом."""
    sx0, sy0, sx1, sy1 = gdf.total_bounds
    mid = (sy0 + sy1) / 2
    cells = (sx1 - sx0 + 0.12) * 111320 * np.cos(np.radians(mid)) / RES_M * (sy1 - sy0 + 0.08) * 111320 / RES_M
    if cells <= MAX_CELLS:
        return [(None, gdf.index)]
    c = gdf.geometry.representative_point()
    key = [f"{int(math.floor(y))}_{int(math.floor(x))}" for x, y in zip(c.x, c.y)]
    groups = {}
    for i, k in zip(gdf.index, key):
        groups.setdefault(k, []).append(i)
    return sorted(groups.items())


def main():
    import geopandas as gpd
    import pandas as pd

    t0 = time.time()
    gdf = gpd.read_file(GEOJSON).to_crs(4326)
    shutil.copy(GEOJSON, GEOJSON.replace(".geojson", "_backup_hydro.geojson"))
    rivers = gpd.read_file(RIVERS).to_crs(4326)
    wetlands = gpd.read_file(WETLANDS).to_crs(4326)
    blocks = blocks_of(gdf)
    if len(blocks) > 1:
        print(f"Территория большая: считаю по блокам 1x1 градус, блоков {len(blocks)}")
    need_slope = "slope_deg" not in gdf.columns or gdf["slope_deg"].isna().all()
    results, lines = [], []
    for k, (key, idx) in enumerate(blocks):
        if key is not None:
            print(f"\n--- блок {k + 1}/{len(blocks)} ({key}), сегментов {len(idx)}")
        cache = DEM_CACHE if key is None else f"dem_cache_{key}.npz"
        res, ln = run_block(gdf.loc[idx], rivers, wetlands, cache, need_slope, pad=0.06 if key is None else 0.12)
        results.append(res)
        lines.append(ln)
    res = pd.concat(results).reindex(gdf.index)
    for col in res.columns:
        gdf[col] = res[col].values
    reaches, dists, via = gdf["flow_reaches_river"].tolist(), gdf["flow_dist_m"].tolist(), gdf["flow_via_wetland"].tolist()
    gdf.to_file(GEOJSON, driver="GeoJSON")
    paths = pd.concat(lines).reindex(gdf.index)
    paths = gpd.GeoDataFrame({"segment_id": gdf["segment_id"], "flow_reaches_river": reaches,
                              "flow_dist_m": dists, "geometry": paths.values}, crs=4326)
    paths = paths[paths.geometry.notna()]
    paths.to_file("flow_paths.geojson", driver="GeoJSON")

    n_ok = int(sum(reaches))
    print(f"\nГОТОВО за {time.time() - t0:.0f} с. Разлив доходит до реки (в пределах {MAX_DIST_M} м) "
          f"у {n_ok} из {len(gdf)} сегментов; по болоту проходит у {int(sum(via))}.")
    if n_ok:
        print(f"Медианная длина пути до реки: {np.median([d for d, r in zip(dists, reaches) if r]):.0f} м")
    print("Дальше: python -m streamlit run app.py")


def run_block(gdf, rivers_all, wetlands_all, dem_cache, need_slope, pad=0.06):
    """Считает уклон и путь разлива для набора сегментов на одной сетке ЦМР.
    Возвращает (таблица колонок по индексам gdf, линии путей по индексам gdf)."""
    import geopandas as gpd
    import pandas as pd
    import rasterio
    import requests
    from rasterio import features
    from rasterio.enums import Resampling
    from rasterio.transform import from_bounds
    from rasterio.warp import reproject
    from shapely.geometry import LineString

    sx0, sy0, sx1, sy1 = gdf.total_bounds
    minx, maxx, miny, maxy = sx0 - pad, sx1 + pad, sy0 - pad * 2 / 3, sy1 + pad * 2 / 3   # запас, чтобы путь не обрывался на краю

    mid_lat = (miny + maxy) / 2
    m_lon, m_lat = 111320 * np.cos(np.radians(mid_lat)), 111320
    res = RES_M
    while True:
        W, H = int((maxx - minx) * m_lon / res), int((maxy - miny) * m_lat / res)
        if W * H <= MAX_CELLS:
            break
        res *= 1.25
    W, H = max(W, 3), max(H, 3)
    dx_m, dy_m = (maxx - minx) / W * m_lon, (maxy - miny) / H * m_lat
    print(f"Сетка {W} x {H} клеток, шаг около {dx_m:.0f} м")

    # ---------------- ЦМР: из кэша или скачиваем открытые плитки Copernicus DEM (ключи не нужны)
    dem = None
    if Path(dem_cache).exists():
        z = np.load(dem_cache)
        if z["dem"].shape == (H, W) and np.allclose(z["bounds"], [minx, miny, maxx, maxy]):
            dem = z["dem"]
            print("ЦМР взята из кэша", dem_cache)
    if dem is None:
        DEM_TILES_DIR.mkdir(exist_ok=True)
        tr_dem = from_bounds(minx, miny, maxx, maxy, W, H)
        dem = np.full((H, W), np.nan, dtype="float32")
        lats = range(int(math.floor(miny)), int(math.floor(maxy)) + 1)
        lons = range(int(math.floor(minx)), int(math.floor(maxx)) + 1)
        for la in lats:
            for lo in lons:
                name = tile_name(la, lo)
                path = DEM_TILES_DIR / f"{name}.tif"
                if not path.exists():
                    print(f"  скачиваю плитку {name} (около 10-30 МБ) ...")
                    r = requests.get(DEM_URL.format(name=name), stream=True, timeout=120)
                    if r.status_code == 404:
                        print("    такой плитки нет (вероятно, вода): пропускаю")
                        continue
                    if r.status_code != 200:
                        raise SystemExit(f"Не удалось скачать плитку ({r.status_code}). Проверьте интернет.")
                    tmp = path.with_suffix(".part")
                    with open(tmp, "wb") as fh:
                        for chunk in r.iter_content(chunk_size=1 << 20):
                            fh.write(chunk)
                    tmp.replace(path)
                with rasterio.open(path) as ds:
                    reproject(source=rasterio.band(ds, 1), destination=dem, dst_transform=tr_dem,
                              dst_crs="EPSG:4326", dst_nodata=np.nan,
                              src_nodata=ds.nodata if ds.nodata is not None else -32767.0,
                              resampling=Resampling.average, init_dest_nodata=False)
        np.savez_compressed(dem_cache, dem=dem, bounds=np.array([minx, miny, maxx, maxy]))
        print("ЦМР подготовлена и сохранена в", dem_cache)

    dem = np.where(dem < -500, np.nan, dem)
    if np.isnan(dem).all():
        raise SystemExit("ЦМР пустая: проверьте интернет и повторите запуск.")
    dem = np.where(np.isnan(dem), np.nanmedian(dem), dem)

    # ---------------- направления стока
    print("Считаю направления стока (30–60 секунд)...")
    to = flow_directions(dem)

    # ---------------- реки и болота -> маски клеток
    tr = from_bounds(minx, miny, maxx, maxy, W, H)

    def mask(g):
        g = g.cx[minx:maxx, miny:maxy]
        shapes = [(s, 1) for s in g.geometry if s is not None and not s.is_empty]
        if not shapes:
            return np.zeros(W * H, dtype=bool)
        return features.rasterize(shapes, out_shape=(H, W), transform=tr, all_touched=True,
                                  fill=0, dtype="uint8").astype(bool).ravel()

    river, wet = mask(rivers_all), mask(wetlands_all)
    print(f"Клеток-рек: {int(river.sum())}, клеток-болот: {int(wet.sum())}")

    # ---------------- трассировка: 5 точек вдоль каждого сегмента, берём самый короткий путь до реки
    def cell(x, y):
        c = int(np.clip((x - minx) / (maxx - minx) * W, 0, W - 1))
        r = int(np.clip((maxy - y) / (maxy - miny) * H, 0, H - 1))
        return r * W + c

    def center(i):
        r, c = divmod(i, W)
        return (minx + (c + 0.5) / W * (maxx - minx), maxy - (r + 0.5) / H * (maxy - miny))

    out = pd.DataFrame(index=gdf.index)
    # ---------------- уклон (раньше считался в 3_threats.py, но доступ к ЦМР через Sentinel Hub закрыт)
    if need_slope:
        gy, gx = np.gradient(dem.astype("float64"), dy_m, dx_m)
        slope = np.degrees(np.arctan(np.hypot(gx, gy))).ravel()
        s_mean, s_max = [], []
        for seg in gdf.geometry:
            pts5 = [seg.interpolate(fr, normalized=True) for fr in (0.0, 0.25, 0.5, 0.75, 1.0)]
            vals = [slope[cell(p.x, p.y)] for p in pts5]
            s_mean.append(round(float(np.mean(vals)), 2))
            s_max.append(round(float(np.max(vals)), 2))
        out["slope_deg"], out["slope_max_deg"] = s_mean, s_max
        print(f"Уклон рассчитан по ЦМР (грубо, шаг сетки около {dx_m:.0f} м): средний {np.mean(s_mean):.2f} град.")

    reaches, dists, via, lines = [], [], [], []
    for seg in gdf.geometry:
        best = None
        for f in (0.0, 0.25, 0.5, 0.75, 1.0):
            p = seg.interpolate(f, normalized=True)
            res_t = trace_path(to, cell(p.x, p.y), W, river, wet, dx_m, dy_m, MAX_DIST_M)
            key = (not res_t[0], res_t[1])          # сначала дошедшие до реки, потом по длине
            if best is None or key < best[0]:
                best = (key, res_t, p)
        ok, d, vw, path = best[1]
        sp = best[2]                                   # точка на трубе, откуда стартовал поток
        reaches.append(int(ok))
        dists.append(round(d, 0))
        via.append(int(vw))
        pts = [(sp.x, sp.y)] + [center(i) for i in path[::2] + ([path[-1]] if len(path) % 2 == 0 else [])]
        lines.append(LineString(pts) if len(pts) >= 2 else None)

    out["flow_reaches_river"] = reaches
    out["flow_dist_m"] = dists
    out["flow_via_wetland"] = via
    return out, pd.Series(lines, index=gdf.index, dtype=object)


if __name__ == "__main__":
    main()