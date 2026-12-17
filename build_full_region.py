"""
build_full_region.py — считает слои для новых участков целого субъекта и добавляет их в демо.

Порядок:
  python 0b_download_overture.py komi      скачать новые трубы, реки, болота, дороги (в build/komi_full/)
  python build_full_region.py komi         посчитать слои и добавить новые участки к Коми
  python build_full_region.py komi merge   только добавить (если слои уже посчитаны)

Что делает (внутри build/<название>_full/):
  1 1_geo_analysis.py   нарезка на сегменты 1 км, расстояние до рек и болот
  2 2c_sentinel_aws.py  NDWI / NDVI Sentinel-2 из открытого архива на Amazon (без аккаунта)
  3 3_threats.py        дороги и просеки
  4 4_geology.py        грунт (SoilGrids), мерзлота, оползни, карст, породы (файлы из geology/)
  6 6_hydrology.py      уклон и путь разлива до реки (по блокам 1x1 градус)
Затем добавляет новые сегменты в конец файлов территории:
  komi -> analyzed_segments.geojson и flow_paths.geojson в корне (номера SEG-2925, SEG-2926, ...)
  perm -> regions/perm/ (номера PERM-1817, ...)
Старые сегменты, их номера и значения не меняются (строки файла переносятся как есть), вымышленный
демо-паспорт для новых номеров дописывается в конец passport_demo.csv.

Повторный запуск merge не задваивает: сегменты, уже добавленные из этой папки, пропускаются (по колонке build_src).
"""
import json
import os
import runpy
import sys
from pathlib import Path

import geopandas as gpd

ROOT = Path(__file__).resolve().parent
TARGETS = {   # куда добавлять: папка с файлами, приставка номеров, значение колонки region
    "komi": (ROOT, "SEG", "komi"),
    "perm": (ROOT / "regions" / "perm", "PERM", "perm"),
}
STEPS = ["1_geo_analysis.py", "2c_sentinel_aws.py", "3_threats.py", "4_geology.py", "6_hydrology.py"]


def run_steps(folder, start):
    os.environ.setdefault("TERRATRACE_GEO", str(ROOT / "geology"))
    cwd = os.getcwd()
    os.chdir(folder)
    try:
        for step in [s for s in STEPS if int(s[0]) >= start]:
            print("\n" + "=" * 60 + f"\nШАГ {step}\n" + "=" * 60)
            sys.argv = [step]
            try:
                runpy.run_path(str(ROOT / step), run_name="__main__")
            except SystemExit as e:
                if e.code not in (None, 0):
                    raise SystemExit(f"Шаг {step} остановился: {e.code}. Продолжить: "
                                     f"python build_full_region.py {folder.name[:-5]} {int(step[0])}")
    finally:
        os.chdir(cwd)


def feature_lines(path):
    """Возвращает (шапка, строки объектов, хвост) GeoJSON-файла в формате GDAL: один объект на строку."""
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    is_feat = [l.startswith(('{ "type": "Feature"', '{"type": "Feature"')) for l in lines]   # GDAL и json.dumps
    i0 = is_feat.index(True)
    i1 = len(is_feat) - 1 - is_feat[::-1].index(True)
    feats = [l.rstrip(",") for l in lines[i0:i1 + 1]]
    return lines[:i0], feats, lines[i1 + 1:]


def append_features(path, new_feats):
    head, feats, tail = feature_lines(path)
    body = ",\n".join(feats + [json.dumps(f, ensure_ascii=False) for f in new_feats])
    Path(path).write_text("\n".join(head) + "\n" + body + "\n" + "\n".join(tail), encoding="utf-8")


def merge(name):
    import importlib.util

    src = ROOT / "build" / f"{name}_full"
    folder, prefix, region = TARGETS[name]
    seg_file, paths_file = folder / "analyzed_segments.geojson", folder / "flow_paths.geojson"

    old = json.loads(seg_file.read_text(encoding="utf-8"))["features"]
    old_cols = list(old[0]["properties"].keys())
    done = {f["properties"].get("build_src") for f in old}
    tag = f"{src.name}"
    if tag in done:
        print(f"Сегменты из {tag} уже добавлены в {seg_file.relative_to(ROOT)}: пропускаю.")
        return
    last = max(int(str(f["properties"]["segment_id"]).split("-")[1]) for f in old)

    new = gpd.read_file(src / "analyzed_segments.geojson").to_crs(4326)
    # что течёт по трубе (как в 7_substance.py)
    spec = importlib.util.spec_from_file_location("substance", ROOT / "7_substance.py")
    sub = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sub)
    pipes = gpd.read_file(src / "pipelines.geojson").to_crs(4326)
    metric = new.estimate_utm_crs()
    j = gpd.sjoin_nearest(new.to_crs(metric)[["geometry"]], pipes[["substance", "geometry"]].to_crs(metric),
                          how="left", max_distance=60)
    j = j[~j.index.duplicated(keep="first")].reindex(new.index)
    new["substance"] = [sub.normalize(x) if x == x else "не указано" for x in j["substance"]]

    # безымянные трубы подписываются так же, как в 1_geo_analysis.py
    new["pipe_name"] = [x if isinstance(x, str) and x.strip() else "Магистральный участок" for x in new["pipe_name"]]
    id_map = {sid: f"{prefix}-{last + k + 1:04d}" for k, sid in enumerate(new["segment_id"])}
    new["segment_id"] = new["segment_id"].map(id_map)
    if "region" in old_cols:          # у Коми в корне колонки region нет: её подставляет app.py
        new["region"] = region
    new["build_src"] = tag
    cols = old_cols + [c for c in ("build_src",) if c not in old_cols]
    for c in cols:
        if c not in new.columns:
            new[c] = None
    feats = json.loads(new[cols + ["geometry"]].to_json(na="null", drop_id=True))["features"]
    for f in feats:     # округление координат, как в файлах GDAL (там 7 знаков после запятой достаточно)
        f["geometry"]["coordinates"] = [[round(x, 7), round(y, 7)] for x, y in f["geometry"]["coordinates"]]
    append_features(seg_file, feats)

    paths = gpd.read_file(src / "flow_paths.geojson").to_crs(4326)
    paths["segment_id"] = paths["segment_id"].map(id_map)
    pf = json.loads(paths[["segment_id", "flow_reaches_river", "flow_dist_m", "geometry"]].to_json(drop_id=True))["features"]
    for f in pf:
        f["geometry"]["coordinates"] = [[round(x, 7), round(y, 7)] for x, y in f["geometry"]["coordinates"]]
    append_features(paths_file, pf)

    # вымышленный демо-паспорт для новых номеров (другое зерно, старые строки не меняются)
    spec = importlib.util.spec_from_file_location("passport", ROOT / "5_demo_passport.py")
    pas = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pas)
    csv = ROOT / "passport_demo.csv"
    seed = 1000 + sum(map(ord, tag))
    rows = pas.make_passport(list(id_map.values()), seed=seed).to_csv(index=False, sep=";", header=False,
                                                                      lineterminator="\r\n")
    with open(csv, "a", encoding="utf-8", newline="") as fh:
        fh.write(rows)

    print(f"Добавлено {len(feats)} сегментов в {seg_file.relative_to(ROOT)} "
          f"({prefix}-{last + 1:04d} … {prefix}-{last + len(feats):04d}), путей разлива: {len(pf)}.")
    print("   по веществу:", new["substance"].value_counts().to_dict())


def main():
    args = sys.argv[1:]
    if not args or args[0] not in TARGETS:
        print("Укажите территорию:", ", ".join(TARGETS), "  пример: python build_full_region.py komi")
        return
    name = args[0]
    folder = ROOT / "build" / f"{name}_full"
    if not (folder / "pipelines.geojson").exists():
        print(f"Сначала: python 0b_download_overture.py {name}")
        return
    if "merge" not in args:
        start = int(args[1]) if len(args) > 1 and args[1].isdigit() else 0
        run_steps(folder, start)
    merge(name)
    print("\nГОТОВО. Проверьте сайт: python -m streamlit run app.py")


if __name__ == "__main__":
    main()
