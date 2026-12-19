"""
7_substance.py — отмечает для каждого участка, что течёт по трубе: нефть, нефтепродукты, газ или «не указано».

Зачем: в OpenStreetMap у части труб вещество не указано, а часть вообще газовая. Для разговора про разливы нефти
это нужно показывать честно и уметь отфильтровать. Скрипт ничего не удаляет: он только добавляет колонку
«substance» в analyzed_segments.geojson (для Коми и для всех папок regions/*) и делает копию файла.

Запуск (из папки проекта):  python 7_substance.py
Можно запускать повторно.
"""
import shutil
from pathlib import Path

import geopandas as gpd

ROOT = Path(__file__).resolve().parent
OIL = {"oil", "crude_oil", "crude", "petroleum"}
FUEL = {"fuel", "diesel", "gasoline", "petrol", "kerosene", "jet_fuel", "heating_oil"}
GAS = {"gas", "natural_gas", "lpg", "methane"}


def normalize(raw):
    """Приводит запись OpenStreetMap к одному из понятных значений."""
    tokens = {t.strip().lower() for t in str(raw or "").split(";") if t.strip()}
    if not tokens:
        return "не указано"
    if tokens & OIL:
        return "нефть"
    if tokens & FUEL:
        return "нефтепродукты"
    if tokens & GAS:
        return "газ"
    return "другое"


def main():
    for folder in [ROOT] + sorted((ROOT / "regions").glob("*")):
        seg_file, pipe_file = folder / "analyzed_segments.geojson", folder / "pipelines.geojson"
        if not (seg_file.exists() and pipe_file.exists()):
            continue
        name = "komi" if folder == ROOT else folder.name
        seg = gpd.read_file(seg_file).to_crs(4326)
        pipes = gpd.read_file(pipe_file)
        pipes = pipes.set_crs(4326) if pipes.crs is None else pipes.to_crs(4326)
        if "substance" not in pipes.columns:
            pipes["substance"] = ""
        pipes["substance"] = pipes["substance"].fillna("").astype(str)

        metric = seg.estimate_utm_crs()
        seg_m, pipes_m = seg.to_crs(metric), pipes[["substance", "geometry"]].to_crs(metric)
        # ближайшая труба в радиусе 60 м от сегмента
        j = gpd.sjoin_nearest(seg_m[["geometry"]], pipes_m, how="left", max_distance=60)
        j = j[~j.index.duplicated(keep="first")].reindex(seg_m.index)
        seg["substance"] = [normalize(x) if x == x else "не указано" for x in j["substance"]]

        shutil.copy(seg_file, str(seg_file).replace(".geojson", "_backup_substance.geojson"))
        seg.to_file(seg_file, driver="GeoJSON")
        print(f"{name}: {seg['substance'].value_counts().to_dict()}")

    print("\nГОТОВО. Теперь перезапустите приложение.")


if __name__ == "__main__":
    main()
