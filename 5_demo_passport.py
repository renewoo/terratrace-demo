"""
5_demo_passport.py — генератор ДЕМО-паспорта трубы с данными ВТД (внутритрубной диагностики).

Зачем: в открытых источниках нет возраста, давления, ЭХЗ и результатов ВТД — их знает только оператор.
Чтобы показать, как платформа работает с такими данными, мы создаём ПРАВДОПОДОБНЫЙ, НО ВЫМЫШЛЕННЫЙ набор.
Файл помечен колонкой is_demo = 1, приложение показывает предупреждение «демо-данные».
Не показывайте эти цифры как реальные, и не используйте их для проверки модели.

Результат: passport_demo.csv (загрузите его в приложении: «Паспорт трубы» -> «Файл паспорта»).
"""
import json

import numpy as np
import pandas as pd

GEOJSON = "analyzed_segments.geojson"
OUT = "passport_demo.csv"
NOW_YEAR = pd.Timestamp.now().year


def make_passport(ids, seed=42):
    """Вымышленный паспорт для списка номеров сегментов. Зерно фиксировано: тот же список -> те же цифры."""
    rng = np.random.default_rng(seed)
    n = len(ids)
    # Участки трубы строились кусками в разные годы: нарезаем трассу на секции по 15–40 сегментов (км),
    # внутри секции год ввода и давление одинаковые — как в реальном паспорте.
    year_built, pressure, ecp_ok = np.zeros(n, int), np.zeros(n), np.zeros(n, bool)
    i = 0
    while i < n:
        size = int(rng.integers(15, 41))
        y = int(rng.integers(1975, 2018))
        p = float(np.round(rng.choice([4.0, 5.5, 6.4, 7.5]), 1))
        ok = bool(rng.random() < (0.9 if y >= 1990 else 0.6))      # ЭХЗ чаще на новых участках
        year_built[i:i + size], pressure[i:i + size], ecp_ok[i:i + size] = y, p, ok
        i += size

    age = NOW_YEAR - year_built
    # Скорость коррозии растёт с возрастом, без ЭХЗ — выше; добавляем шум
    corr = np.clip(0.02 + age * 0.004 + np.where(ecp_ok, 0, 0.06) + rng.normal(0, 0.03, n), 0.01, 0.6)
    repairs = rng.poisson(age / 18)
    incidents = rng.poisson(np.clip(age / 40, 0, 1.2) * 0.35)
    last_insp = rng.integers(max(2008, NOW_YEAR - 14), NOW_YEAR + 1, n)

    # ВТД: число дефектов и глубина (% потери стенки) — вымышленные, в среднем растут с коррозией
    defects = rng.poisson(corr * 12)
    depth = np.where(defects > 0, np.clip(rng.gamma(2.0, 6.0, n) + corr * 30, 3, 85), np.nan)
    types = np.where(defects > 0, rng.choice(["коррозия", "дефект шва", "повреждение изоляции", "трещина"],
                                             n, p=[0.6, 0.15, 0.2, 0.05]), "")

    return pd.DataFrame({
        "segment_id": ids, "pipe_age": age, "pressure_mpa": pressure,
        "last_inspection_year": last_insp, "ecp": np.where(ecp_ok, "да", "нет"),
        "corrosion_rate_mm_year": corr.round(3), "incidents_count": incidents, "repairs_count": repairs,
        "vtd_defect_count": defects, "vtd_max_depth_pct": np.round(depth, 0), "vtd_main_type": types,
        "is_demo": 1,
    })


def main():
    import glob
    ids = []
    for fn in [GEOJSON] + sorted(glob.glob("regions/*/analyzed_segments.geojson")):   # Коми + все добавленные территории
        with open(fn, encoding="utf-8") as f:
            ids += [ft["properties"]["segment_id"] for ft in json.load(f)["features"]]
    make_passport(ids).to_csv(OUT, index=False, sep=";", encoding="utf-8-sig")
    print(f"Готово: {OUT} ({len(ids)} сегментов, секций с разным возрастом и давлением). ДЕМО-ДАННЫЕ, не реальные.")


if __name__ == "__main__":
    main()
