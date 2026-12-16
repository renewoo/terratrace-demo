"""
ml/aer_extract.py — делает из большого архива труб AER (Pipelines_SHP.zip, 168 МБ) маленькую таблицу
только с нефтяными трубами: truth/aer_oil_lines.csv.gz (несколько МБ).

Зачем: большой архив неудобно пересылать и долго читать; для обучения нужны только паспорт трубы,
длина и одна точка на карте.

Запуск (из корня проекта):  python ml/aer_extract.py
Нужно только то, что уже стоит для сайта (pandas).
"""
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prepare_alberta import OIL_PIPE, read_dbf, read_shapes, unpack  # noqa: E402

KEEP = ["LIC_LI_NO", "LICENCE_NO", "SUBSTANCE1", "SEG_STATUS", "LICAPPDATE", "OUT_DIAMET", "WALL_THICK",
        "PIPE_MAOP", "H2S_CONT", "PIP_MATERL", "PIPE_GRADE", "PIPE_TYPE", "EXT_COAT", "INT_COAT",
        "FLD_CTR_NM", "SEG_LENGTH"]


def line_len_mid(geom):
    """Длина линии в км (по сфере) и её средняя точка."""
    parts = [geom["coordinates"]] if geom["type"] == "LineString" else geom["coordinates"]
    total, pts = 0.0, []
    for part in parts:
        for (x1, y1), (x2, y2) in zip(part[:-1], part[1:]):
            dx = math.radians(x2 - x1) * math.cos(math.radians((y1 + y2) / 2))
            dy = math.radians(y2 - y1)
            total += 6371.0 * math.hypot(dx, dy)
        pts.extend(part)
    mid = pts[len(pts) // 2] if pts else (None, None)
    return total, mid[0], mid[1]


def main():
    path = unpack("Pipelines_SHP.zip", "Pipelines_GCS_NAD83")
    print("Читаю таблицу труб ...")
    p = read_dbf(path)
    p = p[p["SUBSTANCE1"].str.contains(OIL_PIPE, case=False, na=False)]
    print(f"  нефтяных участков: {len(p)}. Читаю геометрию ...")
    geoms = read_shapes(path, p.index.tolist())
    rows = []
    for i, r in p.iterrows():
        g = geoms.get(i)
        if g is None:
            continue
        ln, lon, lat = line_len_mid(g)
        rows.append({**{k: r.get(k, "") for k in KEEP}, "len_km": round(ln, 4), "lon": lon, "lat": lat})
    out = ROOT / "truth" / "aer_oil_lines.csv.gz"
    pd.DataFrame(rows).to_csv(out, index=False, compression="gzip")
    print(f"Готово: {out} ({out.stat().st_size / 1e6:.1f} МБ, {len(rows)} участков)")


if __name__ == "__main__":
    main()
