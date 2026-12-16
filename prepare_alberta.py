"""
prepare_alberta.py — готовит данные Альберты (AER) для проверки модели TerraTrace на реальных разливах.

Что делает:
  1. Достаёт из zip-файлов в папке truth нужные слои (разливы и трубы).
  2. Выбирает действующие нефтяные трубы выбранного района (по умолчанию Bonnyville).
  3. Сохраняет их в regions\\<район>\\pipelines.geojson (в таком виде их ждёт run_region.py).
  4. Сохраняет реальные разливы на этих трубах в regions\\<район>\\incidents_truth.geojson.
  5. Печатает рамку района (для скачивания рек, болот, дорог) и сколько получится сегментов.

Запуск (из папки проекта):  python prepare_alberta.py
Другой район:                      python prepare_alberta.py "Grande Prairie"
Не требует geopandas: только стандартная библиотека Python и pandas.
"""
import json
import struct
import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
TRUTH = ROOT / "truth"
FIELD_CENTRE = sys.argv[1] if len(sys.argv) > 1 else "Wainwright"
REGION = FIELD_CENTRE.lower().replace(" ", "_")
SINCE_YEAR = 2010
OIL = "crude|condens|emulsion|bitumen"              # вещество разлива
OIL_PIPE = "crude|condens|emulsion|bitumen|effluent"  # вещество в трубе (Oil-Well Effluent = промысловые нефтяные линии)
# Причины, которые относятся к самой трубе (клапаны, ошибки оператора и т. п. не берём)
PIPE_CAUSES = ["Corrosion Internal", "Corrosion External", "Pipe Body Failure",
               "Damage by Others (contact damage)", "Construction Deficiency",
               "Mechanical Joint Failure", "Miscellaneous Joint Failure"]


def unpack(zip_name, wanted_stem):
    """Достаёт из zip файлы .shp/.shx/.dbf нужного слоя; возвращает путь без расширения."""
    zp = TRUTH / zip_name
    out = TRUTH / "_unpacked" / zip_name.replace(".zip", "")
    if not zp.exists():
        found = list(TRUTH.rglob(wanted_stem + ".shp"))
        if found:
            return found[0].with_suffix("")
        sys.exit(f"Не найден файл {zp}. Положите скачанный {zip_name} в папку {TRUTH}")
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zp) as z:
        for n in z.namelist():
            if Path(n).stem == wanted_stem and Path(n).suffix.lower() in (".shp", ".shx", ".dbf", ".cpg"):
                target = out / Path(n).name
                if not target.exists():
                    print(f"  распаковываю {Path(n).name} ...")
                    with z.open(n) as src, open(target, "wb") as dst:
                        while True:
                            chunk = src.read(1 << 24)
                            if not chunk:
                                break
                            dst.write(chunk)
    return out / wanted_stem


def read_dbf(path):
    """Читает .dbf в таблицу pandas. Номер строки совпадает с номером объекта в .shp (удалённые строки сохраняются)."""
    with open(str(path) + ".dbf", "rb") as f:
        h = f.read(32)
        n = struct.unpack("<I", h[4:8])[0]
        hl, rl = struct.unpack("<HH", h[8:12])
        fields = []
        while True:
            d = f.read(32)
            if d[0] == 0x0D:
                break
            fields.append((d[:11].split(b"\0")[0].decode(), d[16]))
        f.seek(hl)
        rows = []
        for _ in range(n):
            r = f.read(rl)
            p, row = 1, []
            for _, ln in fields:
                row.append(r[p:p + ln].decode("latin1").strip())
                p += ln
            rows.append(row)
    return pd.DataFrame(rows, columns=[x[0] for x in fields])


def read_shapes(path, indexes):
    """Читает геометрию нужных объектов из .shp (быстро, через .shx). Возвращает {номер: геометрия GeoJSON}."""
    out = {}
    with open(str(path) + ".shx", "rb") as fx, open(str(path) + ".shp", "rb") as fs:
        for i in indexes:
            fx.seek(100 + 8 * i)
            off, _ = struct.unpack(">ii", fx.read(8))
            fs.seek(off * 2 + 8)
            stype = struct.unpack("<i", fs.read(4))[0]
            if stype in (1, 11, 21):                                   # точка
                x, y = struct.unpack("<2d", fs.read(16))
                out[i] = {"type": "Point", "coordinates": [x, y]}
            elif stype in (8, 18, 28):                                 # набор точек (так записаны разливы AER)
                fs.read(32)
                npts = struct.unpack("<i", fs.read(4))[0]
                if npts >= 1:
                    x, y = struct.unpack("<2d", fs.read(16))
                    out[i] = {"type": "Point", "coordinates": [x, y]}
            elif stype in (3, 13, 23):                                 # линия
                fs.read(32)
                nparts, npts = struct.unpack("<2i", fs.read(8))
                parts = list(struct.unpack(f"<{nparts}i", fs.read(4 * nparts))) + [npts]
                pts = struct.unpack(f"<{2 * npts}d", fs.read(16 * npts))
                coords = [[[pts[2 * k], pts[2 * k + 1]] for k in range(parts[j], parts[j + 1])] for j in range(nparts)]
                out[i] = ({"type": "LineString", "coordinates": coords[0]} if nparts == 1
                          else {"type": "MultiLineString", "coordinates": coords})
    return out


def num(s):
    return pd.to_numeric(s, errors="coerce")


def tojson(o):
    """Превращает числа numpy в обычные числа Python для записи в JSON."""
    return o.item() if hasattr(o, "item") else None


def main():
    folder = ROOT / "regions" / REGION
    folder.mkdir(parents=True, exist_ok=True)
    print(f"Район: {FIELD_CENTRE}  (папка {folder})\nШаг 1. Достаю слои из zip ...")
    pipes_path = unpack("Pipelines_SHP.zip", "Pipelines_GCS_NAD83")
    inc_path = unpack("FIS_EDD_SHP.zip", "Release_Incidents_GCS_NAD83")

    print("Шаг 2. Читаю таблицы ...")
    p = read_dbf(pipes_path)
    d = read_dbf(inc_path)

    sel = (p["FLD_CTR_NM"].str.lower() == FIELD_CENTRE.lower()) & p["SUBSTANCE1"].str.contains(OIL_PIPE, case=False, na=False) \
        & (p["SEG_STATUS"] == "Operating")
    lines = p[sel].copy()
    lines["key"] = lines["LIC_LI_NO"].str.strip()
    lines = lines.drop_duplicates("key")
    if lines.empty:
        print("Таких труб не найдено. Районы с большим числом нефтяных труб:")
        print(p["FLD_CTR_NM"].str.title().value_counts().head(10).to_string())
        sys.exit()
    print(f"  нефтяных действующих линий: {len(lines)}; длина {num(lines['SEG_LENGTH']).sum():.0f} км")

    print("Шаг 3. Читаю геометрию труб ...")
    geoms = read_shapes(pipes_path, lines.index.tolist())
    feats = []
    for i, r in lines.iterrows():
        if i not in geoms:
            continue
        props = {"name": r["key"], "licence": r["LICENCE_NO"], "substance": r["SUBSTANCE1"],
                 "diam_mm": num(pd.Series([r["OUT_DIAMET"]])).iloc[0], "wall_mm": num(pd.Series([r["WALL_THICK"]])).iloc[0],
                 "material": r["PIP_MATERL"], "int_coat": r["INT_COAT"], "ext_coat": r["EXT_COAT"],
                 "h2s": num(pd.Series([r["H2S_CONT"]])).iloc[0], "maop_kpa": num(pd.Series([r["PIPE_MAOP"]])).iloc[0],
                 "licence_year": r["LICAPPDATE"][:4]}
        props = {k: (None if (isinstance(v, (float,)) or hasattr(v, "item")) and pd.isna(v) else v) for k, v in props.items()}
        feats.append({"type": "Feature", "properties": props, "geometry": geoms[i]})
    (folder / "pipelines.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}, default=tojson), encoding="utf-8")
    xs = [c[0] for f in feats for c in (f["geometry"]["coordinates"] if f["geometry"]["type"] == "LineString"
                                        else [pt for part in f["geometry"]["coordinates"] for pt in part])]
    ys = [c[1] for f in feats for c in (f["geometry"]["coordinates"] if f["geometry"]["type"] == "LineString"
                                        else [pt for part in f["geometry"]["coordinates"] for pt in part])]

    print("Шаг 4. Отбираю реальные разливы ...")
    d["year"] = num(d["INCI_DATE"].str[:4])
    d["key"] = d["LICENCE_NO"].str.strip() + "-" + d["PIPE_NUM"].str.strip()
    inc = d[(d["LICENCE_TY"] == "Pipeline Licence") & d["SUB_REL_1"].str.contains(OIL, case=False, na=False)
            & (d["year"] >= SINCE_YEAR) & d["key"].isin(set(lines["key"]))]
    pts = read_shapes(inc_path, inc.index.tolist())
    ifeats = []
    for i, r in inc.iterrows():
        if i not in pts:
            continue
        ifeats.append({"type": "Feature", "geometry": pts[i], "properties": {
            "incident_id": r["INCIDEN_NO"], "key": r["key"], "date": r["INCI_DATE"], "fail_type": r["FAIL_TYPE"],
            "pipe_damage": r["PIPE_DAMAG"], "substance": r["SUB_REL_1"], "volume_m3": (None if pd.isna(num(pd.Series([r["VOL_REL_1"]])).iloc[0]) else float(num(pd.Series([r["VOL_REL_1"]])).iloc[0])),
            "offsite": r["OFFSITE"], "env_affected": r["ENV_AFFECT"], "sensitive_area": r["SENSI_AREA"],
            "pipe_cause": r["FAIL_TYPE"] in PIPE_CAUSES}})
    (folder / "incidents_truth.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": ifeats},
                                                                default=tojson), encoding="utf-8")
    n_cause = sum(1 for f in ifeats if f["properties"]["pipe_cause"])
    print(f"  разливов с {SINCE_YEAR} года на этих трубах: {len(ifeats)}; из них по причине самой трубы: {n_cause}")
    print(f"  линий с хотя бы одним разливом: {inc['key'].nunique()} из {len(feats)}")
    print(f"  попало в воду/болото: {(inc['ENV_AFFECT'].isin(['Flowing Water', 'Muskeg/Stagnant Water'])).sum()}")

    pad = 0.03
    print("\nРамка района для скачивания рек, болот и дорог (юг, запад, север, восток):")
    print(f"  {min(ys) - pad:.4f}, {min(xs) - pad:.4f}, {max(ys) + pad:.4f}, {max(xs) + pad:.4f}")
    print(f"  центр: широта {sum(ys) / len(ys):.3f}, долгота {sum(xs) / len(xs):.3f}")
    print(f"\nГотово. Файлы: {folder / 'pipelines.geojson'} и {folder / 'incidents_truth.geojson'}")


if __name__ == "__main__":
    main()
