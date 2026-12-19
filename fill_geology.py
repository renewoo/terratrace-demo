"""
fill_geology.py — дозаполняет грунт (SoilGrids) и мерзлоту у участков, добавленных build_full_region.py.

Зачем: эти два слоя качаются с files.isric.org и берутся из файла мерзлоты geology/*PERPROB*.tif,
а в облаке, где считались новые участки, ни того ни другого нет. Пока слоя нет, модель делит его вес между
остальными факторами, и новые участки выглядят рискованнее старых. Скрипт нужно запустить один раз
на компьютере, где работает 4_geology.py (там есть интернет до ISRIC и файл мерзлоты).

Запуск (из папки проекта):  python fill_geology.py
Что делает:
  1. берёт сегменты с колонкой build_src (добавленные) без грунта или без мерзлоты из всех файлов территорий;
  2. прогоняет по ним 4_geology.py во временной папке build/_fill_geology/;
  3. вписывает soil_*, permafrost_prob и geology_sources обратно, меняя только строки этих сегментов.
Можно запускать повторно: уже заполненные сегменты не трогаются.

Перенос результата без git (маленький файл вместо двух больших GeoJSON):
  python fill_geology.py --export fill_geology.csv     после заполнения: выписать значения новых участков
  python fill_geology.py --import fill_geology.csv     на другом компьютере: вписать их в файлы
"""
import importlib.util
import json
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILL = ["soil_ph", "soil_clay_pct", "soil_soc_g_kg", "soil_corrosivity", "permafrost_prob"]


def load_helpers():
    spec = importlib.util.spec_from_file_location("bfr", ROOT / "build_full_region.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def missing(props):
    return props.get("build_src") and any(props.get(k) is None for k in FILL)


def export_csv(path):
    import csv
    bfr = load_helpers()
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["segment_id"] + FILL + ["geology_sources"])
        for f in seg_files():
            for line in bfr.feature_lines(f)[1]:
                if '"build_src"' in line:
                    p = json.loads(line)["properties"]
                    w.writerow([p["segment_id"]] + ["" if p.get(k) is None else p[k] for k in FILL + ["geology_sources"]])
    print("Записано:", path)


def import_csv(path):
    import csv
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    res = {r["segment_id"]: {k: (None if r[k] == "" else (r[k] if k == "geology_sources" else float(r[k])))
                             for k in FILL + ["geology_sources"]} for r in rows}
    write_back(load_helpers(), res)


def seg_files():
    return [ROOT / "analyzed_segments.geojson"] + sorted((ROOT / "regions").glob("*/analyzed_segments.geojson"))


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--export":
        return export_csv(sys.argv[2])
    if len(sys.argv) > 2 and sys.argv[1] == "--import":
        return import_csv(sys.argv[2])
    bfr = load_helpers()
    files = seg_files()
    todo = []
    for f in files:
        _, feats, _ = bfr.feature_lines(f)
        todo += [json.loads(l) for l in feats if '"build_src"' in l and missing(json.loads(l)["properties"])]
    if not todo:
        print("Все добавленные участки уже с грунтом и мерзлотой.")
        return
    print(f"Участков без грунта или мерзлоты: {len(todo)}")

    work = ROOT / "build" / "_fill_geology"
    work.mkdir(parents=True, exist_ok=True)
    (work / "analyzed_segments.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": todo}, ensure_ascii=False), encoding="utf-8")
    os.environ.setdefault("TERRATRACE_GEO", str(ROOT / "geology"))
    cwd = os.getcwd()
    os.chdir(work)
    try:
        sys.argv = ["4_geology.py"]
        runpy.run_path(str(ROOT / "4_geology.py"), run_name="__main__")
    finally:
        os.chdir(cwd)

    res = {}
    for ft in json.loads((work / "analyzed_segments.geojson").read_text(encoding="utf-8"))["features"]:
        p = ft["properties"]
        res[p["segment_id"]] = {k: p.get(k) for k in FILL + ["geology_sources"]}
    filled = sum(1 for v in res.values() if v.get("soil_corrosivity") is not None)
    print(f"\nГрунт получен для {filled} из {len(res)}, мерзлота для "
          f"{sum(1 for v in res.values() if v.get('permafrost_prob') is not None)} из {len(res)}")
    write_back(bfr, res)


def write_back(bfr, res):
    """Вписывает значения res {segment_id: {колонка: значение}} в строки добавленных участков."""
    for f in seg_files():
        head, feats, tail = bfr.feature_lines(f)
        changed = 0
        for i, line in enumerate(feats):
            if '"build_src"' not in line:
                continue
            ft = json.loads(line)
            p = ft["properties"]
            new = res.get(p["segment_id"])
            if not new or not missing(p):
                continue
            for k in FILL:
                if p.get(k) is None and new.get(k) is not None:
                    p[k] = new[k]
            if new.get("geology_sources"):
                p["geology_sources"] = new["geology_sources"]
            feats[i] = json.dumps(ft, ensure_ascii=False)
            changed += 1
        if changed:
            f.write_text("\n".join(head) + "\n" + ",\n".join(feats) + "\n" + "\n".join(tail), encoding="utf-8")
            print(f"{f.relative_to(ROOT)}: обновлено участков {changed}")
    print("\nГОТОВО. Перезапустите сайт.")


if __name__ == "__main__":
    main()
