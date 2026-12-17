"""
scoring.py — модель риска TerraTrace (без Streamlit, чтобы её можно было тестировать отдельно).

Риск = Вероятность отказа (P) x Тяжесть последствий для окружающей среды (C).

P (0–100): состояние трубы + внешние угрозы целостности (дороги/просеки, размыв на склонах у рек)
C (0–100): уязвимость территории (близость рек, болот, увлажнённость по спутнику)

Принципы:
  * Если данных по фактору нет (NaN), фактор НЕ считается нулём: он исключается, веса остальных
    пересчитываются. Так «нет данных» не выглядит как «безопасно».
  * Значения по умолчанию (ползунки) считаются допущением, а не данными: они снижают data_quality.
  * Режим open_only=True полностью исключает факторы паспорта трубы: рейтинг строится только на открытых данных.
  * Все веса и пороги — экспертные допущения, не откалиброванные по истории аварий.
"""
import numpy as np
import pandas as pd

P_LABELS = {
    "age": "Возраст трубы", "pressure": "Давление", "ecp": "Нет ЭХЗ",
    "insp": "Давность обследования", "corrosion": "Скорость коррозии",
    "incidents": "История аварий", "repairs": "История ремонтов",
    "roads": "Дороги / просеки", "slope": "Уклон рельефа",
    "soil": "Коррозионная агрессивность грунта", "permafrost": "Мерзлота / пучение",
    "landslide": "Оползневая опасность", "karst": "Карст",
    "litho": "Геологическая чувствительность (породы)", "vtd": "Дефекты по ВТД",
}
C_LABELS = {"river": "Близость реки", "wetland": "Близость болота", "ndwi": "Вода и заболоченность (спутник, NDWI)",
            "flow": "Путь разлива до реки (по рельефу)"}

# Английские названия факторов (интерфейс на английском: ?lang=en)
P_LABELS_EN = {
    "age": "Pipe age", "pressure": "Pressure", "ecp": "No cathodic protection",
    "insp": "Time since last inspection", "corrosion": "Corrosion rate",
    "incidents": "Incident history", "repairs": "Repair history",
    "roads": "Roads / clearings", "slope": "Terrain slope",
    "soil": "Soil corrosivity", "permafrost": "Permafrost / frost heave",
    "landslide": "Landslide hazard", "karst": "Karst",
    "litho": "Geological sensitivity (rock type)", "vtd": "In-line inspection (ILI) defects",
}
C_LABELS_EN = {"river": "Proximity to river", "wetland": "Proximity to wetland",
               "ndwi": "Water and wetness (satellite, NDWI)", "flow": "Spill path to river (terrain)"}


def labels(lang="ru"):
    """Названия всех факторов (P и C) на нужном языке: ключ фактора -> название."""
    return {**P_LABELS_EN, **C_LABELS_EN} if lang == "en" else {**P_LABELS, **C_LABELS}

# Веса «возраст» и «давление» поправлены по проверке на реальных разливах Альберты (ml/results/README.md):
# давление по паспорту оказалось не признаком риска (трубы с высоким расчётным давлением MAOP ломаются реже),
# поэтому его вес снижен с 8 до 4. Остальные веса по-прежнему экспертные.
DEFAULT_W_P = {"age": 18, "pressure": 4, "ecp": 14, "insp": 9, "corrosion": 14,
               "incidents": 9, "repairs": 6, "roads": 12, "slope": 10,
               "soil": 12, "permafrost": 6, "landslide": 8, "karst": 6, "litho": 5, "vtd": 16}

# Факторы, которые берутся из паспорта трубы (данные оператора). В открытых данных их нет.
PASSPORT_KEYS = ["age", "pressure", "ecp", "insp", "corrosion", "incidents", "repairs", "vtd"]

# Абсолютные пороги NDWI (индекс «вода/влажность» по снимку Sentinel-2): ниже NDWI_DRY — сухо, выше NDWI_WET — вода.
# Ориентировочные значения: проверьте по satellite_preview.jpg и подправьте под свой регион.
NDWI_DRY, NDWI_WET = -0.7, 0.0
DEFAULT_W_C = {"river": 25, "wetland": 35, "ndwi": 25, "flow": 35}

# Возраст: по разливам Альберты риск растёт примерно до 25 лет, дальше выходит на плато
# (разливов на 1000 км: до 10 лет 5, 10–20 лет 12, 20–30 лет 17, старше 30 лет около 15).
# Поэтому фактор возраста = возраст / 25 (было / 50), старше 25 лет — максимум.
AGE_PLATEAU_YEARS = 25

CORE_FIELDS = {"age": "pipe_age", "pressure": "pressure_mpa", "ecp": "ecp_flag", "insp": "last_inspection_year"}
CLASSES = ["низкий", "средний", "высокий", "критический"]
# Внутри модели классы хранятся по-русски; английские названия только для показа
CLASSES_EN = {"низкий": "low", "средний": "medium", "высокий": "high", "критический": "critical"}

# Пороги уровней 1–5 для P и C (шкала 0–100).
LEVEL_THRESHOLDS = [20, 40, 60, 80]
# В режиме «только открытые данные» 8 факторов паспорта трубы исключены, и P на практике не поднимается
# выше ~40–45 (на демо-данных максимум 42). С обычными порогами почти все участки попадают в P1–P2,
# и классы «высокий» и «критический» остаются пустыми. Поэтому для P в этом режиме пороги сжимаются:
# 20/40/60/80 x 0,6 = 12/24/36/48. Это экспертное допущение, как и веса.
P_OPEN_SCALE = 0.6

# Коды первого уровня классификации GLiM -> понятные названия
LITHO_RU = {
    "su": "рыхлые отложения", "ss": "терригенные осадочные породы", "sm": "смешанные осадочные породы",
    "sc": "карбонатные породы", "ev": "эвапориты (соли, гипс)", "mt": "метаморфические породы",
    "pa": "кислые плутонические", "pi": "средние плутонические", "pb": "основные плутонические",
    "va": "кислые вулканические", "vi": "средние вулканические", "vb": "основные вулканические",
    "py": "пирокластические", "wb": "водоём", "ig": "лёд",
}
LITHO_EN = {
    "su": "unconsolidated sediments", "ss": "siliciclastic sedimentary rocks", "sm": "mixed sedimentary rocks",
    "sc": "carbonate rocks", "ev": "evaporites (salt, gypsum)", "mt": "metamorphic rocks",
    "pa": "acid plutonic", "pi": "intermediate plutonic", "pb": "basic plutonic",
    "va": "acid volcanic", "vi": "intermediate volcanic", "vb": "basic volcanic",
    "py": "pyroclastics", "wb": "water body", "ig": "ice",
}


def clip01(x):
    return np.clip(x, 0, 1)


def class_of(score):
    """Класс риска по произведению уровней P и C (матрица 5x5). Единое место для приложения и расчёта."""
    return CLASSES[0] if score <= 4 else CLASSES[1] if score <= 9 else CLASSES[2] if score <= 14 else CLASSES[3]


def _col(df, name):
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype="float64")


def weighted(F, weights):
    """F: факторы 0..1 (NaN = нет данных). Возвращает (оценка 0..100, вклады в баллах, доля покрытых весов)."""
    w = pd.Series({k: float(weights.get(k, 0)) for k in F.columns})
    avail = F.notna()
    wsum = (avail * w).sum(axis=1)
    contrib = (F.fillna(0) * w).div(wsum.replace(0, np.nan), axis=0).fillna(0) * 100
    total_w = max(w.sum(), 1e-9)
    return contrib.sum(axis=1), contrib, wsum / total_w


def build_factors(df, defaults, now_year):
    """Возвращает (FP, FC, real_P) — факторы и маска «это реальные данные, а не допущение»."""
    # --- ядро паспорта: пропуски заполняем допущениями (ползунками), но помним, что это допущения
    age = _col(df, "pipe_age")
    pres = _col(df, "pressure_mpa")
    ecp = _col(df, "ecp_flag")
    insp = _col(df, "last_inspection_year")
    real = pd.DataFrame({"age": age.notna(), "pressure": pres.notna(), "ecp": ecp.notna(), "insp": insp.notna()})
    age = age.fillna(defaults["pipe_age"])
    pres = pres.fillna(defaults["pressure_mpa"])
    ecp = ecp.fillna(1.0 if defaults["ecp_flag"] else 0.0)
    insp = insp.fillna(defaults["last_inspection_year"])

    d_river = _col(df, "dist_to_river_m")
    d_wet = _col(df, "dist_to_wetland_m")
    d_road = _col(df, "dist_to_road_m")
    cross = _col(df, "road_crossings").fillna(0)
    slope = _col(df, "slope_deg")
    ndwi = _col(df, "satellite_ndwi")

    FP = pd.DataFrame(index=df.index)
    FP["age"] = clip01(age / AGE_PLATEAU_YEARS)
    # Давление: если в паспорте есть расчётное давление MAOP, считаем загрузку трубы (рабочее / MAOP).
    # Само по себе высокое давление не опасно: трубы под него толще (проверка на Альберте).
    maop = _col(df, "maop_mpa")
    FP["pressure"] = clip01(pres / 10).where(maop.isna() | (maop <= 0), clip01(pres / maop))
    FP["ecp"] = 1 - ecp
    FP["insp"] = clip01((now_year - insp) / 10)
    FP["corrosion"] = clip01(_col(df, "corrosion_rate_mm_year") / 0.5)
    FP["incidents"] = clip01(_col(df, "incidents_count") / 3)
    FP["repairs"] = clip01(_col(df, "repairs_count") / 5)
    FP["roads"] = np.where(d_road.isna(), np.nan, np.where(cross > 0, 1.0, clip01(1 - d_road / 300)))
    # Близость реки уже учтена в C, поэтому в уклон она не входит (иначе река считалась бы дважды)
    FP["slope"] = clip01(slope / 12)      # NaN, если рельефа нет
    FP["soil"] = clip01(_col(df, "soil_corrosivity"))
    FP["permafrost"] = clip01(_col(df, "permafrost_prob"))
    FP["landslide"] = clip01(_col(df, "landslide_index"))
    FP["karst"] = clip01(_col(df, "karst_index"))
    FP["litho"] = clip01(_col(df, "lithology_risk"))
    v_depth, v_cnt = _col(df, "vtd_max_depth_pct"), _col(df, "vtd_defect_count")
    v_val = 0.7 * clip01(v_depth.fillna(0) / 60) + 0.3 * clip01(v_cnt.fillna(0) / 5)
    FP["vtd"] = v_val.where(v_depth.notna() | v_cnt.notna())

    FC = pd.DataFrame(index=df.index)
    FC["river"] = clip01(1 - d_river / 1000)
    FC["wetland"] = clip01(1 - d_wet / 500)
    FC["ndwi"] = clip01((ndwi - NDWI_DRY) / (NDWI_WET - NDWI_DRY))   # NaN, если снимка нет
    # Путь разлива по рельефу (6_hydrology.py): 1 = поток сразу у реки, 0 = дальше 5 км или до реки не доходит
    reach, fdist, fwet = _col(df, "flow_reaches_river"), _col(df, "flow_dist_m"), _col(df, "flow_via_wetland")
    flow = np.where(reach == 1, clip01(1 - fdist / 5000), np.where(fwet == 1, 0.2, 0.0))
    FC["flow"] = pd.Series(flow, index=df.index).where(reach.notna())

    real_P = pd.DataFrame(index=df.index)
    for k in FP.columns:
        real_P[k] = real[k] if k in real.columns else FP[k].notna()
    # Вымышленный (демо) паспорт не повышает достоверность: его данные приравниваются к допущениям
    demo = _col(df, "is_demo").fillna(0) > 0
    for k in PASSPORT_KEYS:
        if k in real_P.columns:
            real_P[k] = real_P[k] & ~demo
    filled = pd.DataFrame({"pipe_age": age, "pressure_mpa": pres, "ecp_flag": ecp,
                           "last_inspection_year": insp}, index=df.index)
    return FP, FC, real_P, filled


def _level(x, scale=1.0):
    return np.digitize(x, [t * scale for t in LEVEL_THRESHOLDS]) + 1


def prepare_factors(df, defaults, now_year, open_only=False):
    """build_factors() плюс режим open_only: факторы паспорта трубы исключаются (NaN), веса остальных пересчитаются."""
    FP, FC, real_P, filled = build_factors(df, defaults, now_year)
    if open_only:
        FP[PASSPORT_KEYS] = np.nan
        real_P[PASSPORT_KEYS] = False
    return FP, FC, real_P, filled


def risk_from_factors(FP, FC, w_p, w_c):
    """Быстрый расчёт индекса риска без причин и округления (для анализа чувствительности)."""
    P, _, _ = weighted(FP, w_p)
    C, _, _ = weighted(FC, w_c)
    return P * C / 100


def compute(df, defaults, w_p=None, w_c=None, now_year=None, open_only=False, lang="ru"):
    """
    df: таблица сегментов (колонки слоёв и опциональные колонки паспорта; NaN = нет данных).
    defaults: {"pipe_age", "pressure_mpa", "ecp_flag", "last_inspection_year"} — допущения.
    open_only: True = факторы паспорта трубы исключаются полностью (рейтинг только по открытым данным).
    lang: язык текстовых причин ("ru" по умолчанию или "en"); на числа не влияет.
    Возвращает (out, contrib_P, contrib_C); out индексирован как df.
    """
    now_year = now_year or pd.Timestamp.now().year
    w_p = w_p or DEFAULT_W_P
    w_c = w_c or DEFAULT_W_C
    FP, FC, real_P, filled = prepare_factors(df, defaults, now_year, open_only)

    P, CP, covP = weighted(FP, w_p)
    C, CC, covC = weighted(FC, w_c)

    out = pd.DataFrame(index=df.index)
    out["P"] = P.round(1)
    out["C"] = C.round(1)
    out["risk"] = (P * C / 100).round(1)
    out["level_p"] = _level(out["P"], P_OPEN_SCALE if open_only else 1.0)
    out["level_c"] = _level(out["C"])
    score = out["level_p"] * out["level_c"]
    out["risk_class"] = score.map(class_of)
    out["risk_pct_rank"] = (out["risk"].rank(pct=True) * 100).round(0)

    wp = pd.Series({k: float(w_p.get(k, 0)) for k in FP.columns})
    wc = pd.Series({k: float(w_c.get(k, 0)) for k in FC.columns})
    real_share_c = (FC.notna() * wc).sum(axis=1) / max(wc.sum(), 1e-9)
    if open_only:
        # Паспорт трубы в этом режиме не используется вовсе, поэтому он не должен занижать покрытие:
        # считаем, какая доля открытых слоёв (P без паспорта + C) реально есть у сегмента.
        open_keys = [k for k in FP.columns if k not in PASSPORT_KEYS]
        wo = wp[open_keys]
        real_share_open = (real_P[open_keys] * wo).sum(axis=1) / max(wo.sum(), 1e-9)
        out["data_quality"] = (100 * (0.5 * real_share_open + 0.5 * real_share_c)).round(0)
    else:
        real_share_p = (real_P * wp).sum(axis=1) / max(wp.sum(), 1e-9)
        # P (состояние трубы) важнее для достоверности: без паспорта компании качество не может быть высоким
        out["data_quality"] = (100 * (0.7 * real_share_p + 0.3 * real_share_c)).round(0)

    # ---- текстовые причины
    rows = pd.concat([df.reset_index(drop=True), filled.reset_index(drop=True)], axis=1)
    rows = rows.loc[:, ~rows.columns.duplicated(keep="last")].to_dict("records")
    cp_rows, cc_rows = CP.to_dict("records"), CC.to_dict("records")

    def num(r, k, default=np.nan):
        v = r.get(k, default)
        try:
            return float(v)
        except (TypeError, ValueError):
            return default

    def text_p(r):
        d_road = num(r, "dist_to_road_m")
        return {
            "age": f"возраст трубы {num(r, 'pipe_age'):.0f} лет",
            "pressure": (f"давление {num(r, 'pressure_mpa'):.1f} МПа ({num(r, 'pressure_mpa') / num(r, 'maop_mpa') * 100:.0f}% от MAOP)"
                         if num(r, "maop_mpa", 0) > 0 else f"давление {num(r, 'pressure_mpa'):.1f} МПа"),
            "ecp": "нет ЭХЗ",
            "insp": f"обследование в {num(r, 'last_inspection_year'):.0f} г.",
            "corrosion": f"коррозия {num(r, 'corrosion_rate_mm_year'):.2f} мм/год",
            "incidents": f"аварий в истории: {num(r, 'incidents_count'):.0f}",
            "repairs": f"ремонтов: {num(r, 'repairs_count'):.0f}",
            "roads": ("пересечение дорог/просек" if num(r, "road_crossings", 0) > 0
                      else f"дорога в {d_road:.0f} м"),
            "slope": f"уклон {num(r, 'slope_deg'):.0f}°",
            "soil": f"агрессивный грунт (pH {num(r, 'soil_ph'):.1f}, глина {num(r, 'soil_clay_pct'):.0f}%)",
            "permafrost": f"вероятность мерзлоты {num(r, 'permafrost_prob') * 100:.0f}%",
            "landslide": "повышенная оползневая опасность",
            "karst": "карстовая территория",
            "litho": f"породы: {LITHO_RU.get(str(r.get('lithology_class', '')).strip().lower(), r.get('lithology_class', ''))}",
            "vtd": f"по ВТД: дефектов {num(r, 'vtd_defect_count'):.0f}, макс. потеря стенки {num(r, 'vtd_max_depth_pct'):.0f}%",
        }

    def text_p_en(r):
        d_road = num(r, "dist_to_road_m")
        return {
            "age": f"pipe age {num(r, 'pipe_age'):.0f} years",
            "pressure": (f"pressure {num(r, 'pressure_mpa'):.1f} MPa ({num(r, 'pressure_mpa') / num(r, 'maop_mpa') * 100:.0f}% of MAOP)"
                         if num(r, "maop_mpa", 0) > 0 else f"pressure {num(r, 'pressure_mpa'):.1f} MPa"),
            "ecp": "no cathodic protection",
            "insp": f"last inspected in {num(r, 'last_inspection_year'):.0f}",
            "corrosion": f"corrosion {num(r, 'corrosion_rate_mm_year'):.2f} mm/yr",
            "incidents": f"past incidents: {num(r, 'incidents_count'):.0f}",
            "repairs": f"repairs: {num(r, 'repairs_count'):.0f}",
            "roads": ("crosses a road/clearing" if num(r, "road_crossings", 0) > 0
                      else f"road {d_road:.0f} m away"),
            "slope": f"slope {num(r, 'slope_deg'):.0f}°",
            "soil": f"corrosive soil (pH {num(r, 'soil_ph'):.1f}, clay {num(r, 'soil_clay_pct'):.0f}%)",
            "permafrost": f"permafrost probability {num(r, 'permafrost_prob') * 100:.0f}%",
            "landslide": "elevated landslide hazard",
            "karst": "karst area",
            "litho": f"rocks: {LITHO_EN.get(str(r.get('lithology_class', '')).strip().lower(), r.get('lithology_class', ''))}",
            "vtd": f"ILI: {num(r, 'vtd_defect_count'):.0f} defects, max wall loss {num(r, 'vtd_max_depth_pct'):.0f}%",
        }

    def text_c_en(r):
        return {
            "river": ("segment crosses a river" if num(r, "dist_to_river_m") < 1
                      else f"river {num(r, 'dist_to_river_m'):.0f} m away"),
            "wetland": ("segment runs through a wetland" if num(r, "dist_to_wetland_m") < 1
                        else f"wetland {num(r, 'dist_to_wetland_m'):.0f} m away"),
            "ndwi": f"water/wetness from satellite (NDWI {num(r, 'satellite_ndwi'):.2f})",
            "flow": (("segment next to a river: a spill goes straight into the water" if num(r, "flow_dist_m") < 100
                      else f"by terrain, a spill reaches the river in {num(r, 'flow_dist_m'):.0f} m")
                     if num(r, "flow_reaches_river", 0) == 1 else "spill drains into a wetland, does not reach a river"),
        }

    def text_c(r):
        return {
            "river": ("участок пересекает реку" if num(r, "dist_to_river_m") < 1
                      else f"река в {num(r, 'dist_to_river_m'):.0f} м"),
            "wetland": ("участок проходит по болоту" if num(r, "dist_to_wetland_m") < 1
                        else f"болото в {num(r, 'dist_to_wetland_m'):.0f} м"),
            "ndwi": f"вода/заболоченность по спутнику (NDWI {num(r, 'satellite_ndwi'):.2f})",
            "flow": (("участок у реки: разлив сразу попадает в воду" if num(r, "flow_dist_m") < 100
                      else f"по рельефу разлив дойдёт до реки за {num(r, 'flow_dist_m'):.0f} м")
                     if num(r, "flow_reaches_river", 0) == 1 else "разлив стекает в болото, до реки не доходит"),
        }

    def reasons(contrib, r, texts, n):
        top = sorted(contrib.items(), key=lambda kv: kv[1], reverse=True)[:n]
        parts = [f"{texts[k]} (+{v:.0f})" for k, v in top if v >= 2]
        return "; ".join(parts) if parts else ("no significant factors" if lang == "en" else "значимых факторов нет")

    tp, tc = (text_p_en, text_c_en) if lang == "en" else (text_p, text_c)
    out["reasons_p"] = [reasons(cp_rows[i], rows[i], tp(rows[i]), 3) for i in range(len(rows))]
    out["reasons_c"] = [reasons(cc_rows[i], rows[i], tc(rows[i]), 2) for i in range(len(rows))]
    return out, CP, CC