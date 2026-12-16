"""
fix_ids.py — исправляет номера сегментов у добавленных территорий и показывает, какие слои у них подключены.

Зачем: у Перми и Усинска номера получились такие же, как у Коми (SEG-0001, SEG-0002...). Из-за повторов
приложение путает участки (в списке один, а в объяснении другой). Скрипт заменяет SEG- на PERM-, USIN- и т.д.
Можно запускать повторно: уже исправленное он не трогает. Данные Коми не меняются.

Запуск (из папки проекта):  python fix_ids.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CHECK = ["satellite_ndwi", "soil_corrosivity", "permafrost_prob", "landslide_index", "karst_index",
         "slope_deg", "flow_reaches_river", "dist_to_road_m"]


def share(features, key):
    """Доля сегментов, у которых слой заполнен."""
    if not features:
        return 0
    ok = sum(1 for ft in features if ft["properties"].get(key) is not None
             and ft["properties"].get(key) == ft["properties"].get(key))
    return round(100 * ok / len(features))


reports = {}
main_file = ROOT / "analyzed_segments.geojson"
if main_file.exists():
    reports["komi"] = json.loads(main_file.read_text(encoding="utf-8"))["features"]

for folder in sorted((ROOT / "regions").glob("*")):
    name, prefix = folder.name, folder.name.upper()[:4]
    for fn in ("analyzed_segments.geojson", "flow_paths.geojson"):
        p = folder / fn
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        changed = 0
        for ft in data["features"]:
            props = ft["properties"]
            sid = str(props.get("segment_id", ""))
            if sid.startswith("SEG-"):
                props["segment_id"] = prefix + sid[3:]      # SEG-0595 -> PERM-0595
                changed += 1
            if fn.startswith("analyzed"):
                props["region"] = name
        p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        print(f"{name}/{fn}: переименовано номеров: {changed}")
        if fn.startswith("analyzed"):
            reports[name] = data["features"]

print("\nКакие слои подключены (доля сегментов с данными, %):")
print(f"{'территория':<12}{'сегм.':>7}" + "".join(f"{k.replace('_', ' ')[:14]:>16}" for k in CHECK))
for name, feats in reports.items():
    print(f"{name:<12}{len(feats):>7}" + "".join(f"{share(feats, k):>16}" for k in CHECK))
print("\nДальше: python 5_demo_passport.py, затем перезапустите приложение.")