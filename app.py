import base64
import io
import math
from datetime import datetime
from pathlib import Path

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

import report
import scoring
import sensitivity

_fav = Path(__file__).parent / "assets" / "favicon.png"
st.set_page_config(page_title="TerraTrace", page_icon=str(_fav) if _fav.exists() else "🛢️", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Manrope:wght@700;800&display=swap');
:root {--tt-lime: #BAF543;}
.stApp, .stApp p, .stApp li, .stApp td, .stApp th, .stApp label, .stApp input, .stApp textarea,
.stApp [data-baseweb="select"] div, .stApp button p {font-family: 'IBM Plex Sans', 'Segoe UI', sans-serif !important;}
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {font-family: 'Manrope', 'IBM Plex Sans', sans-serif !important;
                                           font-weight: 800; letter-spacing: -0.3px;}
.stApp [data-testid="stIconMaterial"], .stApp span[class*="material"] {font-family: 'Material Symbols Rounded' !important;}
.block-container {padding-top: 1.6rem; max-width: 1500px;}
header[data-testid="stHeader"] {background: transparent;}
[data-testid="stSidebar"] {background: #080908; border-right: 1px solid rgba(186,245,67,.18);}
[data-testid="stMetric"] {background: #0C0F0A; border: 1px solid rgba(186,245,67,.28); border-radius: 12px;
                          padding: 14px 18px;}
[data-testid="stMetricLabel"] p {text-transform: uppercase; letter-spacing: .06em; font-size: .66rem !important;
                                 font-weight: 600; color: var(--tt-lime) !important;}
[data-testid="stMetricValue"] {font-family: 'Manrope', sans-serif !important; font-weight: 800;}
[data-testid="stExpander"] {border: 1px solid rgba(186,245,67,.28); border-radius: 12px;}
[data-testid="stAlert"] {border-radius: 12px;}
[data-testid="stTab"] {padding: 10px 14px 12px !important;}
[data-testid="stTab"] p {font-size: 1.12rem !important; font-weight: 600 !important;}
[data-testid="stTab"][aria-selected="true"] p {color: var(--tt-lime) !important;}
.st-key-region label p {font-size: 1.05rem !important;}
[data-baseweb="tag"] {background-color: #141A0F !important; border: 1px solid rgba(186,245,67,.55) !important;
                      border-radius: 8px !important;}
[data-baseweb="tag"], [data-baseweb="tag"] * {color: #F2F5EE !important;}
[data-baseweb="tag"] svg {fill: var(--tt-lime) !important;}
[data-testid="stDownloadButton"] button {border: 1px solid var(--tt-lime); background: transparent;}
[data-testid="stDownloadButton"] button:hover {background: var(--tt-lime);}
[data-testid="stDownloadButton"] button:hover p {color: #000 !important;}
.tt-hero {border-radius: 18px; padding: 16px 28px 14px; margin: 0 0 1.2rem 0; border: 1px solid rgba(186,245,67,.25);}
.tt-kicker {color: var(--tt-lime); font-weight: 600; letter-spacing: .16em; font-size: .78rem; text-transform: uppercase;}
.stApp .tt-hero h1 {font-size: 2.1rem; line-height: 1.05; margin: .3rem 0 0 0; padding: 0; color: #fff !important;}
.stApp .tt-hero h1 span, .tt-brand span {color: var(--tt-lime) !important;}
.tt-rule {width: 120px; height: 4px; background: var(--tt-lime); border-radius: 3px; margin: .55rem 0;}
.tt-sub {color: #E6E8E0; font-size: 1.05rem; max-width: 46rem; margin: 0;}
.tt-brand {font-family: 'Manrope', sans-serif; font-weight: 800; font-size: 1.7rem; color: #fff;
           letter-spacing: -.5px; margin: .2rem 0 .6rem 0;}
.tt-footer {color: #8A8F86; font-size: .8rem; border-top: 1px solid rgba(186,245,67,.2); margin-top: 2.5rem; padding-top: 1rem;}
.tt-status {border: 1px solid rgba(186,245,67,.28); border-radius: 10px; padding: 10px 14px; background: #0C0F0A;
             color: #D9DDD0; font-size: .9rem; margin: .4rem 0 1rem 0;}
.tt-dot {display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: var(--tt-lime); margin-right: 9px;}
.tt-leg {margin-right: 18px; font-size: .9rem;}
.tt-leg i {display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 6px; vertical-align: -1px;}
.tt-hint {opacity: .65; font-size: .85rem;}
@media (max-width: 700px) {.tt-hero {padding: 22px 20px;} .tt-hero h1 {font-size: 2.2rem;}}
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ язык интерфейса
# Русский по умолчанию. Английская версия только по ссылке с ?lang=en (для иностранных экспертов),
# переключателя в интерфейсе нет. Внутри модели всё по-русски (классы, вещества); перевод только при показе.
_brand = st.sidebar.container()          # логотип и подпись наверху боковой панели
LANG = "en" if str(st.query_params.get("lang", "ru")).lower() == "en" else "ru"
EN = LANG == "en"


def T(ru, en):
    """Текст на языке интерфейса: русский по умолчанию, английский при ?lang=en."""
    return en if EN else ru


ROOT = Path(__file__).parent
DATA = ROOT / "analyzed_segments.geojson"
# Территории = субъекты РФ. Усинск входит в Республику Коми, поэтому его папка regions/usinsk/ при загрузке
# относится к "komi". Номера сегментов (USIN-0001…) при этом не меняются.
REGION_NAMES = {"komi": "Республика Коми", "perm": "Пермский край"}
REGION_NAMES_EN = {"komi": "Komi Republic", "perm": "Perm Krai"}
REGION_MERGE = {"usinsk": "komi"}
SUBSTANCE_EN = {"газ": "gas", "нефть": "crude oil", "нефтепродукты": "oil products", "не указано": "not specified"}
NOW_YEAR = datetime.now().year

OSM_TILES = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
ESRI_TILES = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"


def map_view(bounds, width=900, height=560, max_zoom=16):
    """Центр и масштаб, при которых участок [запад, юг, восток, север] целиком помещается в окно карты.
    Считаем сами, а не через fit_bounds: карта на скрытой вкладке строится с окном нулевого размера,
    и fit_bounds тогда отдаляет её до всего мира (так было на вкладке «Геология»)."""
    w, s_, e, n = (float(v) for v in bounds)
    merc = lambda lat: math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))
    dx = max((e - w) / 360, 1e-6)
    dy = max((merc(n) - merc(s_)) / (2 * math.pi), 1e-6)
    zoom = math.floor(math.log2(min(width * 0.85 / 256 / dx, height * 0.85 / 256 / dy)))
    return [(s_ + n) / 2, (w + e) / 2], int(min(max(zoom, 3), max_zoom))


def make_map(default="osm", max_zoom=18, bounds=None, height=560):
    """Карта с двумя подложками: обычная (OSM) и спутник. Первая в списке показывается по умолчанию.
    max_zoom — потолок приближения (у спутника Esri дальше определённого масштаба серый фон «нет данных»).
    bounds — какой участок показать сразу при открытии."""
    center, zoom = map_view(bounds, height=height, max_zoom=min(max_zoom, 16)) if bounds is not None else ([60, 55], 4)
    m = folium.Map(location=center, zoom_start=zoom, tiles=None, max_zoom=max_zoom, world_copy_jump=False)
    # Убираем флаг в подписи «Leaflet» (подписи OpenStreetMap и Esri остаются: их требует лицензия)
    m.get_root().header.add_child(folium.Element("<style>.leaflet-attribution-flag {display: none !important;}</style>"))
    layers = {
        "osm": (T("Карта OSM", "OSM map"), OSM_TILES, "© OpenStreetMap contributors"),
        "sat": (T("Спутник (Esri)", "Satellite (Esri)"), ESRI_TILES, "Esri World Imagery"),
    }
    for key in [default] + [k for k in layers if k != default]:
        name, url, attr = layers[key]
        folium.TileLayer(url, attr=attr, name=name, overlay=False, control=True,
                          max_zoom=max_zoom, max_native_zoom=min(max_zoom, 18)).add_to(m)
    return m


@st.cache_data
def hero_html(lang="ru"):
    """Шапка в стиле презентации. Если есть assets/hero.jpg (или .png), он ложится фоном."""
    bg = "radial-gradient(circle at 88% 15%, rgba(186,245,67,.20), transparent 42%), #050505"
    for name, mime in (("hero.jpg", "jpeg"), ("hero.jpeg", "jpeg"), ("hero.png", "png")):
        p = ROOT / "assets" / name
        if p.exists():
            b64 = base64.b64encode(p.read_bytes()).decode()
            bg = ("linear-gradient(90deg, rgba(0,0,0,.94) 0%, rgba(0,0,0,.72) 45%, rgba(0,0,0,.2) 100%), "
                  f"url(data:image/{mime};base64,{b64}) right center / cover no-repeat")
            break
    return ('<div class="tt-hero" style="background:' + bg + '">'
            '<div class="tt-kicker">TerraTrace · Pipeline risk intelligence</div>'
            + ('<h1>Inspection <span>priority</span> map</h1><div class="tt-rule"></div>'
               '<p class="tt-sub">Which oil pipeline kilometres to inspect first, and why: open data, Sentinel satellites, terrain and geology</p>'
               if lang == "en" else
               '<h1>Карта приоритетов <span>инспекции</span></h1><div class="tt-rule"></div>'
               '<p class="tt-sub">Где проверять нефтепроводы в первую очередь и почему: открытые данные, спутники Sentinel, рельеф и геология</p>')
            + '</div>')

CLASS_COLORS = {"низкий": "#3DDC84", "средний": "#FFD93D", "высокий": "#FF9F43", "критический": "#FF4D4D"}
LEVEL_COLORS = {1: "#3DDC84", 2: "#A8E063", 3: "#FFD93D", 4: "#FF9F43", 5: "#FF4D4D"}
ALL_LABELS = scoring.labels(LANG)
P_LAB = scoring.P_LABELS_EN if EN else scoring.P_LABELS
C_LAB = scoring.C_LABELS_EN if EN else scoring.C_LABELS
PASSPORT_COLS = ["pipe_age", "pressure_mpa", "maop_mpa", "last_inspection_year", "ecp_flag",
                 "corrosion_rate_mm_year", "incidents_count", "repairs_count",
                 "vtd_defect_count", "vtd_max_depth_pct", "vtd_main_type", "is_demo"]
GEO_LAYERS = {
    T("Коррозионная агрессивность грунта", "Soil corrosivity"): "soil_corrosivity",
    T("Вероятность мерзлоты", "Permafrost probability"): "permafrost_prob",
    T("Оползневая опасность", "Landslide hazard"): "landslide_index",
    T("Карст", "Karst"): "karst_index",
    T("Геологическая чувствительность (породы, GLiM)", "Geological sensitivity (rock type, GLiM)"): "lithology_risk",
}


def region_label(r):
    return (REGION_NAMES_EN if EN else REGION_NAMES).get(r, r)


def cls_label(c):
    """Класс риска для показа (внутри данных он хранится по-русски)."""
    return scoring.CLASSES_EN.get(c, c) if EN else c


def substance_label(v):
    return SUBSTANCE_EN.get(v, v) if EN else v


def geom_parts(g):
    """Линия или набор линий -> список массивов (долгота, широта) для схемы в PDF."""
    if g is None or g.is_empty:
        return []
    parts = list(g.geoms) if hasattr(g, "geoms") else [g]
    return [np.array([(c[0], c[1]) for c in p.coords], dtype=float) for p in parts]


def sidebar_checks(label, options, default, fmt=str, key="", help=None):
    """Фильтр флажками: надёжно читается на любой теме (в отличие от «таблеток» мультивыбора)."""
    st.sidebar.markdown(f"**{label}**")
    if help:
        st.sidebar.caption(help)
    return [o for o in options if st.sidebar.checkbox(fmt(o), value=(o in default), key=f"{key}_{o}")]


@st.cache_data
def load():
    """Читает основную территорию (Коми) и все добавленные из папок regions/<название>/."""
    parts = []
    for p in [DATA] + sorted((ROOT / "regions").glob("*/analyzed_segments.geojson")):
        if p.exists():
            part = gpd.read_file(p).to_crs(4326)
            if "region" not in part.columns:
                part["region"] = "komi" if p == DATA else p.parent.name
            part["region"] = part["region"].replace(REGION_MERGE)
            parts.append(part)
    return gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=4326)


@st.cache_data(show_spinner=False)
def stability_for(seg_table, defaults, w_p, w_c, now_year, open_only, top_n, lang="ru"):
    """Анализ чувствительности для одной территории (кэшируется: пересчёт только при смене весов или данных)."""
    return sensitivity.analyze(seg_table, defaults, w_p, w_c, now_year, open_only, top_n=top_n, lang=lang)


@st.cache_data
def load_paths():
    files = [ROOT / "flow_paths.geojson"] + sorted((ROOT / "regions").glob("*/flow_paths.geojson"))
    parts = [gpd.read_file(p).to_crs(4326) for p in files if p.exists()]
    return gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=4326) if parts else None


def parse_ecp(s):
    m = s.astype(str).str.strip().str.lower()
    out = pd.Series(np.nan, index=s.index, dtype="float64")
    out[m.isin(["1", "1.0", "true", "да", "yes", "y", "есть", "+"])] = 1.0
    out[m.isin(["0", "0.0", "false", "нет", "no", "n", "-"])] = 0.0
    return out


if not DATA.exists():
    st.error(T("Не найден analyzed_segments.geojson рядом с app.py", "analyzed_segments.geojson not found next to app.py"))
    st.stop()
g = load()
if g["segment_id"].duplicated().any():
    st.error(T(f"В данных {int(g['segment_id'].duplicated().sum())} повторяющихся номеров сегментов. "
               f"Запустите fix_ids.py.",
               f"The data has {int(g['segment_id'].duplicated().sum())} duplicate segment IDs. Run fix_ids.py."))
    st.stop()

# ------------------------------------------------------------------ боковая панель
_logo = next((p for p in (ROOT / "assets" / "logo.png", ROOT / "assets" / "logo.jpg") if p.exists()), None)
if _logo:
    _brand.image(str(_logo))
else:
    _brand.markdown('<div class="tt-brand">Terra<span>Trace</span></div>', unsafe_allow_html=True)
_brand.caption(T("Приоритизация инспекций трубопроводов: вероятность отказа × тяжесть последствий для среды",
                 "Pipeline inspection prioritisation: failure probability × environmental consequence severity"))
# Газопроводы не показываем: при утечке газа нефтяного разлива нет, а модель последствий C — про разлив.
if "substance" in g.columns:
    g = g[g["substance"].ne("газ") | g["substance"].isna()].reset_index(drop=True)
REGIONS = sorted(g["region"].dropna().unique())

MODES = {
    "open": T("Только открытые данные (без паспорта трубы)", "Open data only (no pipe records)"),
    "demo": T("Демо-паспорт (пример данных оператора, вымышленный)", "Demo pipe records (example operator data, fictional)"),
    "passport": T("Загрузить свой паспорт трубы (CSV / Excel)", "Upload your pipe records (CSV / Excel)"),
}
MODE = st.sidebar.radio(T("Внутренние данные трубы", "Pipe internal data"), list(MODES), format_func=MODES.get,
                        help=T("В первом режиме возраст, давление, ЭХЗ, коррозия, ремонты, аварии и ВТД не "
                               "используются вовсе: рейтинг строится только на открытых данных.",
                               "In the first mode, age, pressure, cathodic protection, corrosion, repairs, incidents "
                               "and in-line inspection are not used at all: the ranking uses open data only."))
mode = MODES[MODE]
OPEN = MODE == "open"
# Допущения для участков, которых нет в паспорте. Демо-паспорт покрывает все участки, поэтому ползунки
# нужны только при загрузке своего файла: там они задают значения для участков, которых в файле нет.
defaults = {"pipe_age": 25, "pressure_mpa": 5.5, "ecp_flag": True, "last_inspection_year": NOW_YEAR - 5}
if MODE == "passport":
    with st.sidebar.expander(T("Значения для участков, которых нет в файле", "Values for segments missing from the file")):
        d_age = st.slider(T("Возраст трубы, лет", "Pipe age, years"), 0, 60, 25, key="d_age")
        # Рабочее давление нефтепроводов около 5–12 МПа, у промысловых труб бывает ниже, поэтому от 2
        d_pres = st.slider(T("Рабочее давление, МПа", "Operating pressure, MPa"), 2.0, 12.0, 5.5, 0.1, key="d_pres")
        d_ecp = st.checkbox(T("Есть электрохимзащита (ЭХЗ)", "Cathodic protection present"), value=True, key="d_ecp")
        d_insp = st.slider(T("Год последнего обследования", "Year of last inspection"), 2000, NOW_YEAR, NOW_YEAR - 5,
                           key="d_insp")
    defaults = {"pipe_age": d_age, "pressure_mpa": d_pres, "ecp_flag": d_ecp, "last_inspection_year": d_insp}

passport = None

if MODE == "demo":
    _demo = ROOT / "passport_demo.csv"
    if _demo.exists():
        passport = pd.read_csv(_demo, sep=None, engine="python")
        passport.columns = [str(c).replace("\ufeff", "").strip().lower() for c in passport.columns]
    else:
        st.sidebar.error(T("Файл passport_demo.csv не найден рядом с app.py. Запустите: python 5_demo_passport.py",
                           "passport_demo.csv not found next to app.py. Run: python 5_demo_passport.py"))

if MODE == "passport":
    template = pd.DataFrame({
        "segment_id": ["SEG-0001", "SEG-0002"], "pipe_age": [30, 12], "pressure_mpa": [6.4, 5.5],
        "maop_mpa": [7.4, 9.9], "last_inspection_year": [2019, 2023], "ecp": [T("да", "yes"), T("нет", "no")],
        "corrosion_rate_mm_year": [0.15, 0.05], "incidents_count": [1, 0], "repairs_count": [2, 0]})
    st.sidebar.download_button(T("Скачать шаблон CSV", "Download CSV template"), template.to_csv(index=False, sep=";").encode("utf-8-sig"),
                               "passport_template.csv", "text/csv")
    up = st.sidebar.file_uploader(T("Файл паспорта", "Pipe records file"), type=["csv", "xlsx", "xls"])
    if up is not None:
        try:
            passport = (pd.read_excel(up) if up.name.lower().endswith(("xlsx", "xls"))
                        else pd.read_csv(up, sep=None, engine="python"))
            passport.columns = [str(c).replace("\ufeff", "").strip().lower() for c in passport.columns]
            if "segment_id" not in passport.columns:
                st.sidebar.error(T("В файле нет колонки segment_id", "The file has no segment_id column"))
                passport = None
        except Exception as e:
            st.sidebar.error(T(f"Не удалось прочитать файл: {e}", f"Could not read the file: {e}"))
            passport = None
    st.sidebar.caption(T("Данные обрабатываются только в вашей сессии и не сохраняются на сервере.",
                         "Data is processed only in your session and is not stored on the server."))

with st.sidebar.expander(T("Веса модели (экспертные)", "Model weights (expert)")):
    st.caption(T("Вероятность отказа (P)", "Failure probability (P)"))
    w_p = {k: (v if (OPEN and k in scoring.PASSPORT_KEYS)
               else st.slider(P_LAB[k], 0, 50, v, key=f"wp_{k}"))
           for k, v in scoring.DEFAULT_W_P.items()}
    st.caption(T("Тяжесть последствий (C)", "Consequence severity (C)"))
    w_c = {k: st.slider(C_LAB[k], 0, 50, v, key=f"wc_{k}") for k, v in scoring.DEFAULT_W_C.items()}

COLOR_MODES = {"class": T("Итоговый риск (класс)", "Overall risk (class)"),
               "P": T("Вероятность отказа P", "Failure probability P"),
               "C": T("Тяжесть последствий C", "Consequence severity C")}
color_mode = st.sidebar.selectbox(T("Раскраска карты", "Map colouring"), list(COLOR_MODES), format_func=COLOR_MODES.get)
classes_shown = sidebar_checks(T("Показывать классы риска", "Show risk classes"), scoring.CLASSES, scoring.CLASSES,
                               fmt=cls_label, key="cls")

# ------------------------------------------------------------------ данные + расчёт
df = g.copy()
matched = 0
if passport is not None:
    passport["segment_id"] = passport["segment_id"].astype(str).str.strip()
    if "ecp" in passport.columns and "ecp_flag" not in passport.columns:
        passport["ecp_flag"] = parse_ecp(passport["ecp"])
    keep = ["segment_id"] + [c for c in PASSPORT_COLS if c in passport.columns]
    passport = passport[keep].drop_duplicates("segment_id")
    df["segment_id"] = df["segment_id"].astype(str)
    df = df.merge(passport, on="segment_id", how="left")
    matched = int(df[[c for c in keep if c != "segment_id"]].notna().any(axis=1).sum())

out, CP, CC = scoring.compute(df, defaults, w_p, w_c, NOW_YEAR, open_only=OPEN, lang=LANG)
df = df.join(out)
df["color"] = {
    "class": df["risk_class"].map(CLASS_COLORS),
    "P": df["level_p"].map(LEVEL_COLORS),
    "C": df["level_c"].map(LEVEL_COLORS),
}[color_mode]

has_demo = (not OPEN and "is_demo" in df.columns
            and bool(pd.to_numeric(df["is_demo"], errors="coerce").fillna(0).gt(0).any()))

# ------------------------------------------------------------------ шапка
st.markdown(hero_html(LANG), unsafe_allow_html=True)
_sat = [region_label(r) for r in REGIONS
        if "satellite_ndwi" in df.columns and df.loc[df["region"] == r, "satellite_ndwi"].notna().any()]
_sat_txt = ", ".join(_sat) if _sat else T("нет", "none")
with st.expander(T("О прототипе: что здесь настоящее, а что демо", "About the prototype: what is real and what is demo")):
    st.markdown(f"""
**Real (open data):** pipeline routes (OpenStreetMap, incomplete), rivers and wetlands, roads, terrain (Copernicus DEM), Sentinel-2 imagery (water and wetness; available for: {_sat_txt}), soils (SoilGrids), lithology (GLiM), permafrost, landslides, karst.

**Demo (fictional):** age, pressure, cathodic protection, corrosion, repairs, incidents and in-line inspection results. Only the operator has such data. You can upload your own pipe records in the sidebar.

**What the index shows:** a relative order of segments for prioritising inspections. It is not a probability of failure and not leak detection: the weights are expert-set and have not yet been validated against real incidents.

**Which pipelines are shown:** crude oil, oil products and pipelines with no product specified. Gas pipelines are not shown: a gas leak causes no oil spill.
""" if EN else f"""
**Настоящее (открытые данные):** трассы трубопроводов (OpenStreetMap, карта неполная), реки и болота, дороги, рельеф (Copernicus DEM), снимки Sentinel-2 (вода и заболоченность; есть для: {_sat_txt}), грунты (SoilGrids), литология (GLiM), мерзлота, оползни, карст.

**Демо (вымышленное):** возраст, давление, электрохимзащита, коррозия, ремонты, аварии и результаты внутритрубной диагностики. Такие данные есть только у оператора. Свой паспорт трубы можно загрузить в боковой панели.

**Что показывает индекс:** относительный порядок участков для приоритизации инспекций. Это не вероятность аварии и не обнаружение утечек: веса экспертные, проверки на реальных авариях пока нет.

**Какие трубы показаны:** нефть, нефтепродукты и трубы без указания вещества. Газопроводы не показаны: при утечке газа нефтяного разлива нет.
""")

# Один выбор территории на всё приложение: карта, матрица, геология, сток и список ПОУ показывают её.
# Рейтинг всё равно строится внутри одной территории (наборы слоёв у территорий разные).
REGION = st.radio(T("Территория", "Area"), REGIONS, horizontal=True, format_func=region_label, key="region",
                  index=REGIONS.index("perm") if "perm" in REGIONS else 0)
_in = (df["region"] == REGION).to_numpy()
df, CP, CC = df[_in], CP[_in], CC[_in]

# Все предупреждения в одном контейнере: так элементы ниже не сдвигаются при смене режима,
# и во время пересчёта на экране не остаётся вторая (старая) копия цифр и вкладок.
_notes = st.container()
avg_q = float(df["data_quality"].mean())
# В режиме открытых данных data_quality — доля открытых слоёв у сегмента, а не достоверность оценки
Q_LABEL = (T("Покрытие открытыми слоями", "Open-layer coverage") if OPEN else T("Достоверность", "Data confidence"))
with _notes:
    if has_demo:
        st.warning(T("Демо: возраст, давление, ЭХЗ и результаты ВТД вымышленные. Они показывают, как платформа "
                     "работает с данными оператора, и не отражают реальное состояние трубы.",
                     "Demo: age, pressure, cathodic protection and in-line inspection results are fictional. They show "
                     "how the platform works with operator data and do not reflect a real pipe."), icon="⚠️")
    elif MODE == "passport" and passport is not None:
        st.success(T(f"Паспорт: данные найдены для {matched} из {len(g)} сегментов. Для остальных используются "
                     f"значения из боковой панели.",
                     f"Pipe records: data found for {matched} of {len(g)} segments. The rest use the values from "
                     f"the sidebar."))
        if avg_q < 50:
            st.warning(T(f"Достоверность данных низкая (в среднем {avg_q:.0f}%): большая часть внутренних параметров "
                         f"трубы — допущения. Ранжирование сейчас отражает в основном внешние факторы.",
                         f"Data confidence is low (average {avg_q:.0f}%): most internal pipe parameters are "
                         f"assumptions. The ranking currently reflects mainly external factors."))

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric(T("Сегментов", "Segments"), f"{len(df):,}".replace(",", " "))
c2.metric(T("Критический класс", "Critical class"), int((df["risk_class"] == "критический").sum()),
          help=T("Класс по матрице 5×5: критический, когда и вероятность отказа, и тяжесть последствий высокие.",
                 "Class from the 5×5 matrix: critical when both failure probability and consequence severity are high."))
c3.metric(T("Высокий класс", "High class"), int((df["risk_class"] == "высокий").sum()))
c4.metric(T("Макс. индекс риска", "Max risk index"), f"{df['risk'].max():.0f}",
          help=T("Индекс = P × C / 100, шкала относительная: 100 означало бы максимум вероятности и максимум последствий одновременно.",
                 "Index = P × C / 100 on a relative scale: 100 would mean maximum probability and maximum consequence at once."))
c5.metric(T("Покрытие открытыми слоями", "Open-layer coverage") if OPEN else T("Покрытие данными", "Data coverage"),
          f"{avg_q:.0f}%",
          help=(T("Какая доля открытых слоёв (дороги, рельеф, грунт, геология, реки, болота, спутник) есть у сегментов. "
                  "Паспорт трубы в этом режиме не используется и сюда не входит.",
                  "Share of open layers (roads, terrain, soil, geology, rivers, wetlands, satellite) available for the "
                  "segments. Pipe records are not used in this mode and are not counted here.") if OPEN else
                T("Доля полной модели, покрытая реальными данными, а не допущениями.",
                  "Share of the full model covered by real data rather than assumptions.")))

tab_map, tab_matrix, tab_geo, tab_flow, tab_top, tab_info = st.tabs(
    [T("Карта", "Map"), T("Матрица риска", "Risk matrix"), T("Геология", "Geology"), T("Сток разлива", "Spill path"),
     T("Потенциально опасные участки", "Potentially hazardous sections"), T("Методика и ограничения", "Method and limitations")])

# ------------------------------------------------------------------ карта
with tab_map:
    view = df.loc[df["risk_class"].isin(classes_shown),
                  ["segment_id", "risk_class", "risk", "P", "C", "data_quality", "reasons_p", "reasons_c",
                   "color", "geometry"]].copy()
    view["risk_class"] = view["risk_class"].map(cls_label)
    m = make_map("osm", bounds=df.total_bounds, height=640)   # тёмная подложка CARTO убрана: она требует ключ

    if len(view):
        folium.GeoJson(
            view,
            name=T("Сегменты трубопровода", "Pipeline segments"),
            style_function=lambda ft: {"color": ft["properties"]["color"], "weight": 5, "opacity": 0.9},
            highlight_function=lambda ft: {"weight": 9, "opacity": 1},
            # При наведении только короткая подсказка (влезает у любого края карты),
            # полная карточка участка — по клику, под картой.
            tooltip=folium.GeoJsonTooltip(
                fields=["segment_id", "risk_class", "risk"],
                aliases=(["Segment", "Class", "Risk index"] if EN else ["Сегмент", "Класс", "Индекс риска"])),
        ).add_to(m)
    folium.LayerControl().add_to(m)
    _click = st_folium(m, height=640, use_container_width=True, returned_objects=["last_active_drawing"],
                       key="main_map")
    _props = ((_click or {}).get("last_active_drawing") or {}).get("properties") or {}
    if _props.get("segment_id") in set(view["segment_id"]):
        st.session_state["map_seg"] = _props["segment_id"]
    _lg = "".join(f'<span class="tt-leg"><i style="background:{CLASS_COLORS[c]}"></i>{cls_label(c)}</span>'
                  for c in ["критический", "высокий", "средний", "низкий"])
    st.markdown(f'<div>{_lg}<span class="tt-hint">'
                + T('Нажмите на участок: его карточка с причинами появится под картой. '
                    'Спутник: кнопка слоёв справа вверху.',
                    'Click a segment: its card with the reasons appears below the map. '
                    'Satellite: layer button at the top right.')
                + '</span></div>', unsafe_allow_html=True)

    # Карточка выбранного участка: под картой, на всю ширину, причины по строкам.
    _sel = st.session_state.get("map_seg")
    if _sel in set(view["segment_id"]):
        _r = view.loc[view["segment_id"] == _sel].iloc[0]

        def _reasons(txt):
            items = [x.strip() for x in str(txt or "").split(";") if x.strip() and x.strip() != "—"]
            return "\n".join(f"- {x}" for x in items) if items else T("_нет заметных факторов_",
                                                                      "_no notable factors_")

        with st.container(border=True):
            st.markdown(T(f"#### Участок {_sel} · {_r['risk_class']} класс",
                          f"#### Segment {_sel} · class: {_r['risk_class']}"))
            k1, k2, k3, k4 = st.columns(4)
            k1.metric(T("Индекс риска", "Risk index"), f"{_r['risk']:.1f}")
            k2.metric(T("Вероятность P", "Probability P"), f"{_r['P']:.1f}")
            k3.metric(T("Последствия C", "Consequence C"), f"{_r['C']:.1f}")
            k4.metric(f"{Q_LABEL}, %", f"{_r['data_quality']:.0f}")
            c1, c2 = st.columns(2)
            c1.markdown(T("**Почему может случиться отказ (P)**", "**Why a failure may happen (P)**")
                        + "\n\n" + _reasons(_r["reasons_p"]))
            c2.markdown(T("**Что пострадает при разливе (C)**", "**What a spill would harm (C)**")
                        + "\n\n" + _reasons(_r["reasons_c"]))

# ------------------------------------------------------------------ матрица
with tab_matrix:
    st.markdown(T("**Сколько сегментов попадает в каждую ячейку** (вероятность отказа × тяжесть последствий, "
                  "уровни 1–5)",
                  "**How many segments fall into each cell** (failure probability × consequence severity, levels 1–5)"))
    cnt = df.groupby(["level_c", "level_p"]).size()
    rows_html = ""
    for lc in [5, 4, 3, 2, 1]:
        cells = f"<td style='padding:6px 10px;opacity:.7'>C{lc}</td>"
        for lp in [1, 2, 3, 4, 5]:
            s = lp * lc
            cls = scoring.class_of(s)
            n = int(cnt.get((lc, lp), 0))
            cells += (f"<td style='background:{CLASS_COLORS[cls]};color:#111;text-align:center;"
                      f"padding:14px 22px;border:2px solid #050505;font-weight:600'>{n}</td>")
        rows_html += f"<tr>{cells}</tr>"
    head = ("<tr><td></td>"
            + "".join(f"<td style='text-align:center;opacity:.7'>P{i}</td>" for i in range(1, 6))
            + "</tr>")
    st.markdown(f"<table style='border-collapse:collapse'>{head}{rows_html}</table>", unsafe_allow_html=True)
    st.caption(T("Ось X — вероятность отказа (P1 низкая → P5 высокая). Ось Y — тяжесть последствий для окружающей среды.",
                 "X axis: failure probability (P1 low → P5 high). Y axis: environmental consequence severity."))

# ------------------------------------------------------------------ геология
with tab_geo:
    avail = [k for k, c in GEO_LAYERS.items() if c in df.columns and df[c].notna().any()]
    if not avail:
        st.info(T("Геологических данных пока нет. Запустите в терминале: python 4_geology.py",
                  "No geological data yet. Run in a terminal: python 4_geology.py"))
    else:
        layer = st.selectbox(T("Слой", "Layer"), avail)
        col = GEO_LAYERS[layer]
        gv = df[["segment_id", col, "geometry"]].copy()
        gv["color"] = ["#9e9e9e" if pd.isna(v) else LEVEL_COLORS[int(np.digitize(v, [.2, .4, .6, .8])) + 1]
                       for v in gv[col]]
        gv[col] = gv[col].round(2)
        mg = make_map("osm", bounds=df.total_bounds, height=560)
        folium.GeoJson(gv, style_function=lambda ft: {"color": ft["properties"]["color"], "weight": 5, "opacity": 0.9},
                       tooltip=folium.GeoJsonTooltip(fields=["segment_id", col], aliases=[T("Сегмент", "Segment"), layer])).add_to(mg)
        folium.LayerControl().add_to(mg)
        st_folium(mg, height=560, use_container_width=True, returned_objects=[], key="geo_map")
        _gl = "".join(f'<span class="tt-leg"><i style="background:{c}"></i>{t}</span>' for c, t in
                      [(LEVEL_COLORS[5], T("высокая опасность", "high hazard")), (LEVEL_COLORS[3], T("средняя", "medium")),
                       (LEVEL_COLORS[1], T("низкая", "low")), ("#9e9e9e", T("нет данных", "no data"))])
        st.markdown(f"<div>{_gl}</div>", unsafe_allow_html=True)
    with st.expander(T("Подробнее: что это за слои, покрытие и источники", "More: what these layers are, coverage and sources")):
        st.markdown(T("Геологические слои — **внешние причины коррозии и механических повреждений**. "
                      "Шкала 0–1: чем выше, тем сильнее фактор повышает вероятность отказа.",
                      "Geological layers are **external causes of corrosion and mechanical damage**. "
                      "Scale 0–1: the higher, the more the factor raises failure probability."))
        cov = []
        for name, col_name in GEO_LAYERS.items():
            n_ok = int(df[col_name].notna().sum()) if col_name in df.columns else 0
            cov.append({T("Слой", "Layer"): name, T("Сегментов с данными", "Segments with data"): n_ok,
                        T("Покрытие, %", "Coverage, %"): round(100 * n_ok / len(df))})
        st.dataframe(pd.DataFrame(cov), hide_index=True)
        if "geology_sources" in df.columns:
            _src = [s for s in df["geology_sources"].dropna().unique() if s != "нет"]
            if EN:
                _src_en = {"грунт:": "soil:", "мерзлота:": "permafrost:", "оползни:": "landslides:", "карст:": "karst:",
                           "литология:": "lithology:", "колонка": "column", " м;": " m;"}
                for _a, _b in _src_en.items():
                    _src = [x.replace(_a, _b) for x in _src]
            if _src:
                st.caption(T("Источники: ", "Sources: ") + " | ".join(_src))

# ------------------------------------------------------------------ сток разлива
with tab_flow:
    st.markdown(T("**Куда потечёт нефть при утечке**", "**Where oil will flow in a leak**"))
    if "flow_reaches_river" not in df.columns or not df["flow_reaches_river"].notna().any():
        st.info(T("Данных стока пока нет. Запустите в терминале: python 6_hydrology.py",
                  "No spill-path data yet. Run in a terminal: python 6_hydrology.py"))
    else:
        _fd = df
        n_ok = int(_fd["flow_reaches_river"].fillna(0).sum())
        near = _fd.loc[_fd["flow_reaches_river"] == 1, "flow_dist_m"]
        a1, a2 = st.columns(2)
        a1.metric(T("Разлив доходит до реки", "Spill reaches a river"), T(f"{n_ok} из {len(_fd)}", f"{n_ok} of {len(_fd)}"))
        a2.metric(T("Путь проходит по болоту", "Path crosses a wetland"), int(_fd["flow_via_wetland"].fillna(0).sum()))

        fp = load_paths()
        _cand = _fd[(_fd["flow_reaches_river"] == 1) & (_fd["flow_dist_m"] >= 100)]
        if len(_cand) == 0:
            _cand = _fd
        ids = _cand.nlargest(20, "risk")["segment_id"].tolist()
        sid = st.selectbox(T("Сегмент (20 самых рискованных, где поток стекает к реке)",
                             "Segment (20 riskiest where the flow reaches a river)"), ids, key="flow_sel")
        one = df[df["segment_id"] == sid]
        r1 = one.iloc[0]
        _wet = r1["flow_via_wetland"] == 1
        if pd.isna(r1["flow_reaches_river"]):
            st.write(T(f"**{sid}:** путь разлива для этого сегмента не рассчитан (нет данных рельефа).",
                       f"**{sid}:** no spill path computed for this segment (no terrain data)."))
        elif r1["flow_reaches_river"] == 1 and r1["flow_dist_m"] < 100:
            st.write(T(f"**{sid}:** участок пересекает реку или проходит вплотную к ней "
                       f"(до воды {r1['flow_dist_m']:.0f} м). Путь разлива по рельефу здесь не строится: "
                       f"это переход через водную преграду.",
                       f"**{sid}:** the segment crosses a river or runs right next to it "
                       f"({r1['flow_dist_m']:.0f} m to water). No terrain spill path is traced here: "
                       f"this is a water crossing."))
        elif r1["flow_reaches_river"] == 1:
            st.write(T(f"**{sid}:** по модели разлив дойдёт до реки примерно за **{r1['flow_dist_m']:.0f} м**"
                       + (", проходя по болоту." if _wet else "."),
                       f"**{sid}:** per the model, a spill reaches the river in about **{r1['flow_dist_m']:.0f} m**"
                       + (", passing through a wetland." if _wet else ".")))
        else:
            st.write(T(f"**{sid}:** до реки в пределах 5 км поток не доходит"
                       + (" (стекает в болото)." if _wet else "."),
                       f"**{sid}:** the flow does not reach a river within 5 km"
                       + (" (drains into a wetland)." if _wet else ".")))
        _fl_map = []   # слои карты: строим после того, как известны границы сегмента и пути
        _fl_map.append(lambda mf: folium.GeoJson(one[["segment_id", "geometry"]],
                       style_function=lambda ft: {"color": "#d73027", "weight": 6}).add_to(mf))
        bds = list(one.total_bounds)
        if fp is not None:
            pth = fp[fp["segment_id"] == sid]
            if len(pth):
                _fl_map.append(lambda mf: folium.GeoJson(
                    pth[["segment_id", "geometry"]],
                    style_function=lambda ft: {"color": "#1f78b4", "weight": 4, "dashArray": "6"}).add_to(mf))
                pb = pth.total_bounds
                bds = [min(bds[0], pb[0]), min(bds[1], pb[1]), max(bds[2], pb[2]), max(bds[3], pb[3])]
        mf = make_map("osm", max_zoom=16, bounds=bds, height=520)   # дальше 16 у спутника Esri серый фон
        for _add in _fl_map:
            _add(mf)
        folium.LayerControl().add_to(mf)
        st_folium(mf, height=520, use_container_width=True, returned_objects=[], key="flow_map")
        st.markdown('<div><span class="tt-leg"><i style="background:#d73027"></i>' + T("сегмент трубы", "pipe segment")
                    + '</span><span class="tt-leg"><i style="background:#1f78b4"></i>'
                    + T("путь разлива (пунктир)", "spill path (dashed)") + '</span></div>', unsafe_allow_html=True)
        with st.expander(T("Подробнее: как считается путь разлива", "More: how the spill path is computed")):
            st.markdown(T("По рельефу (Copernicus DEM) для каждого сегмента строится путь самого крутого спуска и "
                          "проверяется, дойдёт ли поток до реки. Чем короче путь до воды, тем тяжелее последствия.",
                          "For each segment, the steepest-descent path is traced over the terrain (Copernicus DEM) to "
                          "check whether the flow reaches a river. The shorter the path to water, the more severe the "
                          "consequences."))
            st.markdown(T(f"Медианный путь до реки у участков, где разлив до неё доходит: "
                          f"**{near.median():.0f} м**." if len(near) else "Медианный путь до реки: нет данных.",
                          f"Median path to the river for segments whose spill reaches it: "
                          f"**{near.median():.0f} m**." if len(near) else "Median path to river: no data."))
            st.caption(T("Упрощённая модель: не учитывает объём утечки, вязкость нефти, снег и лёд, канавы и насыпи. "
                         "Для каждого километра проверяются 5 точек вдоль сегмента, берётся самый короткий путь до реки "
                         "(оценка «с запасом»). Рельеф усреднён до сетки около 90 м.",
                         "Simplified model: ignores leak volume, oil viscosity, snow and ice, ditches and embankments. "
                         "Five points along each kilometre are checked and the shortest path to a river is kept "
                         "(a conservative estimate). Terrain is averaged to a ~90 m grid."))

# ------------------------------------------------------------------ потенциально опасные участки (ПОУ)
with tab_top:
    _tr = REGION
    st.subheader(T("20 потенциально опасных участков, по убыванию риска",
                   "20 potentially hazardous sections, by descending risk"))
    # Склеиваем соседние участки: берём 100 самых рискованных сегментов, объединяем те, что лежат
    # не дальше 300 м друг от друга, и показываем лучший сегмент из каждой группы.
    cand = df[df["region"] == _tr].nlargest(max(20, min(100, int(0.1 * (df["region"] == _tr).sum()))), "risk").copy()
    _geoms = list(cand.to_crs(cand.estimate_utm_crs()).geometry)
    _parent = list(range(len(_geoms)))

    def _find(i):
        while _parent[i] != i:
            _parent[i] = _parent[_parent[i]]
            i = _parent[i]
        return i

    for _i in range(len(_geoms)):
        for _j in range(_i + 1, len(_geoms)):
            if _geoms[_i].distance(_geoms[_j]) <= 300:
                _parent[_find(_i)] = _find(_j)
    cand["_grp"] = [_find(_i) for _i in range(len(_geoms))]
    _cnt = cand.groupby("_grp").size()
    top = cand.sort_values("risk", ascending=False).groupby("_grp").head(1).copy()
    top["n_seg"] = top["_grp"].map(_cnt)
    top = top.nlargest(20, "risk").copy()

    # Устойчивость к весам: остаётся ли участок в верхушке рейтинга, если веса другие.
    # «Верхушка» = столько самых рискованных сегментов, сколько понадобилось, чтобы собрать эти 20 участков.
    _reg_df = df[df["region"] == _tr]
    _depth = int(_reg_df["risk"].rank(ascending=False, method="max").loc[top.index].max())
    with st.spinner(T("Проверяем устойчивость рейтинга к весам…", "Checking how robust the ranking is to weights…")):
        _stab = stability_for(pd.DataFrame(_reg_df.drop(columns="geometry")), defaults, w_p, w_c, NOW_YEAR, OPEN,
                              max(20, _depth), LANG)
    _ps = _stab["per_segment"]
    top["stab_share"] = _ps.loc[top.index, "in_top_share"]
    top["устойчивость"] = [f"{lab} ({sh:.0%})" for lab, sh in
                           zip(_ps.loc[top.index, "stability"], top["stab_share"])]
    top["держится_на"] = _ps.loc[top.index, "depends_on"].replace("", "—")
    top["матрица"] = [f"P{lp} × C{lc}" for lp, lc in zip(top["level_p"], top["level_c"])]
    top["risk_class"] = top["risk_class"].map(cls_label)
    _mid = top.geometry.representative_point()
    top["lat"], top["lon"] = _mid.y.round(6), _mid.x.round(6)
    top["yandex_maps"] = [f"https://yandex.ru/maps/?pt={lo},{la}&z=15&l=sat,skl"
                          for la, lo in zip(top["lat"], top["lon"])]
    # Названия колонок таблицы и файлов CSV / Excel на языке интерфейса
    if EN:
        _cn = {"n_seg": "segments_nearby", "risk": "risk_index", "risk_class": "class", "матрица": "matrix",
               "data_quality": ("open_layer_coverage_%" if OPEN else "data_confidence_%"),
               "reasons_p": "reasons_probability", "reasons_c": "reasons_consequence",
               "устойчивость": "weight_robustness", "держится_на": "depends_on_factor"}
    else:
        _cn = {"n_seg": "сегментов_рядом", "risk": "индекс_риска", "risk_class": "класс", "матрица": "матрица",
               "data_quality": ("покрытие_открытыми_слоями_%" if OPEN else "достоверность_%"),
               "reasons_p": "причины_вероятность", "reasons_c": "причины_последствия",
               "устойчивость": "устойчивость", "держится_на": "держится_на"}
    out_t = top[["segment_id", "n_seg", "lat", "lon", "risk", "risk_class", "матрица", "P", "C", "data_quality",
                 "reasons_p", "reasons_c", "устойчивость", "держится_на", "yandex_maps"]].rename(columns=_cn)
    if has_demo:
        st.warning(T("Демо: причины, связанные с возрастом, ЭХЗ, коррозией и ВТД, основаны на вымышленных "
                     "данных паспорта.",
                     "Demo: reasons involving age, cathodic protection, corrosion and in-line inspection are based on "
                     "fictional pipe records."))
    st.dataframe(out_t[["segment_id"] + [_cn[c] for c in ("n_seg", "risk", "risk_class", "матрица")] + ["P", "C"]
                       + [_cn[c] for c in ("устойчивость", "держится_на", "reasons_p", "reasons_c")] + ["yandex_maps"]],
                 hide_index=True,
                 column_config={"yandex_maps": st.column_config.LinkColumn(T("Карта", "Map"),
                                                                           display_text=T("открыть", "open")),
                                _cn["устойчивость"]: st.column_config.TextColumn(
                                    T("Устойчивость к весам", "Robustness to weights"),
                                    help=T("В какой доле из 200 сценариев со случайными весами (каждый вес ±50%) "
                                           "участок остаётся в верхушке рейтинга.",
                                           "Share of 200 scenarios with random weights (each weight ±50%) in which "
                                           "the segment stays at the top of the ranking.")),
                                _cn["держится_на"]: st.column_config.TextColumn(
                                    T("Держится на факторе", "Depends on factor"),
                                    help=T("Если убрать этот фактор из модели, участок выпадает из верхушки рейтинга.",
                                           "If this factor is removed from the model, the segment drops out of the top.")),
                                _cn["reasons_p"]: st.column_config.TextColumn(
                                    T("Причины (вероятность)", "Reasons (probability)"), width="large"),
                                _cn["reasons_c"]: st.column_config.TextColumn(
                                    T("Причины (последствия)", "Reasons (consequence)"), width="large")})
    _p_thr = [round(t * (scoring.P_OPEN_SCALE if OPEN else 1)) for t in scoring.LEVEL_THRESHOLDS]
    with st.expander(T("Как читать таблицу", "How to read the table")):
        st.markdown(T("- Рейтинг строится внутри одной территории: набор слоёв у территорий разный, поэтому индексы "
                      "разных территорий напрямую не сравниваются.\n"
                      f"- Пороги уровней P: {' / '.join(map(str, _p_thr))}; пороги уровней C: "
                      f"{' / '.join(map(str, scoring.LEVEL_THRESHOLDS))}.",
                      "- The ranking is built within one area: areas have different sets of layers, so indices from "
                      "different areas are not directly comparable.\n"
                      f"- P level thresholds: {' / '.join(map(str, _p_thr))}; C level thresholds: "
                      f"{' / '.join(map(str, scoring.LEVEL_THRESHOLDS))}."))
        st.caption(T("Соседние километры с высоким индексом объединены: показан самый рискованный сегмент, "
                     "в колонке «сегментов_рядом» — сколько сегментов из 10% самых рискованных лежат рядом (в пределах 300 м). "
                     f"Координаты и {Q_LABEL.lower()} — в файлах CSV и Excel. "
                     "Порядок — по индексу риска (P × C / 100), а класс — по ячейке матрицы 5×5 (уровни P и C): "
                     "участок с P или C чуть ниже порога уровня может стоять выше по индексу, но получить класс ниже.",
                     "Adjacent high-index kilometres are merged: the riskiest segment is shown, and the "
                     "«segments_nearby» column says how many of the top 10% riskiest segments lie close by (within 300 m). "
                     f"Coordinates and {Q_LABEL.lower()} are in the CSV and Excel files. "
                     "Order is by risk index (P × C / 100), while the class comes from the 5×5 matrix cell (P and C levels): "
                     "a segment with P or C just below a level threshold can rank higher by index but get a lower class."))

    with st.expander(T("Насколько рейтинг зависит от весов", "How much the ranking depends on the weights")):
        _sm, _n = _stab["summary"], _stab["top_n"]
        _cnt_lab = top["stab_share"].map(sensitivity.stability_label).value_counts()
        st.markdown(f"""
The model weights are expert-set. To check that the ranking does not hinge on specific numbers, we recomputed it
**{_stab['n_runs']} times**, each time changing all weights at random within **±{_stab['spread']:.0%}** of the current ones.
The top of the ranking here is the {_n} riskiest segments of the area: the 20 sections are picked from them.

- Segments in the list: {len(top)}. Stable (at the top in 90% of scenarios or more): **{_cnt_lab.get('устойчиво', 0)}**;
  mostly stable (60–90%): **{_cnt_lab.get('скорее устойчиво', 0)}**;
  weight-dependent (under 60%): **{_cnt_lab.get('зависит от весов', 0)}**.
- The order of all segments barely changes: rank correlation (Spearman) {_sm['spearman_median']:.3f}
  (1 = same order).
- In a typical scenario {_sm['overlap_median']:.0%} of the original segments stay at the top,
  in the worst 5% of scenarios {_sm['overlap_p5']:.0%}.
""" if EN else f"""
Веса модели экспертные. Чтобы понять, не держится ли рейтинг на конкретных числах, мы пересчитали его
**{_stab['n_runs']} раз**, каждый раз меняя все веса случайно в пределах **±{_stab['spread']:.0%}** от текущих.
Верхушка рейтинга здесь — {_n} самых рискованных сегментов территории: из них выбраны 20 участков.

- Участков в списке: {len(top)}. Устойчивы (в верхушке в 90% сценариев и чаще): **{_cnt_lab.get('устойчиво', 0)}**;
  скорее устойчивы (60–90%): **{_cnt_lab.get('скорее устойчиво', 0)}**;
  зависят от весов (реже 60%): **{_cnt_lab.get('зависит от весов', 0)}**.
- Порядок всех сегментов почти не меняется: корреляция рангов (Спирмен) {_sm['spearman_median']:.3f}
  (1 = порядок тот же).
- В типичном сценарии в верхушке остаётся {_sm['overlap_median']:.0%} исходных участков,
  в худших 5% сценариев — {_sm['overlap_p5']:.0%}.
""")
        st.caption(T("Что будет, если убрать один фактор целиком: сколько участков верхушки останется на месте. "
                     "Чем меньше число, тем сильнее рейтинг опирается на этот фактор.",
                     "What happens if one factor is removed entirely: how many top segments stay in place. "
                     "The smaller the number, the more the ranking relies on that factor."))
        _bf = _stab["by_factor"].sort_values("kept")
        st.dataframe(pd.DataFrame({
            T("Фактор", "Factor"): _bf["label"],
            T("Группа", "Group"): _bf["group"].map({"P": T("вероятность", "probability"),
                                                    "C": T("последствия", "consequence")}),
            T("Остаётся в верхушке", "Stays at the top"): [T(f"{k} из {t}", f"{k} of {t}")
                                                          for k, t in zip(_bf["kept"], _bf["top_n"])]}),
            hide_index=True)

    d1, d2 = st.columns(2)
    d1.download_button(T("Скачать CSV", "Download CSV"), out_t.to_csv(index=False, sep=";").encode("utf-8-sig"),
                       "terratrace_hazardous_sections.csv", "text/csv")
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        out_t.to_excel(w, index=False, sheet_name=T("ПОУ", "Hazardous sections"))
    d2.download_button(T("Скачать Excel", "Download Excel"), buf.getvalue(), "terratrace_hazardous_sections.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    st.subheader(T("Почему участок в списке", "Why this section is on the list"))
    sel = st.selectbox(T("Сегмент", "Segment"), top["segment_id"].tolist())
    pos = int(np.where(df["segment_id"].values == sel)[0][0])
    r = df.iloc[pos]
    st.write(T(f"**{r['risk_class'].capitalize()} класс** (ячейка матрицы P{r['level_p']} × C{r['level_c']}), "
               f"индекс риска {r['risk']:.1f} "
               f"(вероятность P = {r['P']:.1f}, последствия C = {r['C']:.1f}). "
               f"{Q_LABEL + (' данных' if not OPEN else '')}: {r['data_quality']:.0f}%.",
               f"**{cls_label(r['risk_class']).capitalize()} class** (matrix cell P{r['level_p']} × C{r['level_c']}), "
               f"risk index {r['risk']:.1f} "
               f"(probability P = {r['P']:.1f}, consequence C = {r['C']:.1f}). "
               f"{Q_LABEL}: {r['data_quality']:.0f}%."))
    b1, b2 = st.columns(2)
    with b1:
        st.caption(T("Что повышает вероятность отказа (вклад в P, баллы)",
                     "What raises failure probability (contribution to P, points)"))
        s = CP.iloc[pos].rename(index=ALL_LABELS)
        st.bar_chart(s[s > 0].sort_values(ascending=False))
    with b2:
        st.caption(T("Что повышает тяжесть последствий (вклад в C, баллы)",
                     "What raises consequence severity (contribution to C, points)"))
        s = CC.iloc[pos].rename(index=ALL_LABELS)
        st.bar_chart(s[s > 0].sort_values(ascending=False))

    _NODATA = T("нет данных", "no data")

    def _fmt(v, f="{:.0f}"):
        if v is None or pd.isna(v):
            return _NODATA
        try:
            return f.format(float(v))
        except (TypeError, ValueError):
            return str(v)

    _litho = r.get("lithology_class")
    _litho_txt = (_NODATA if _litho is None or pd.isna(_litho)
                  else (scoring.LITHO_EN if EN else scoring.LITHO_RU).get(str(_litho).strip().lower(), str(_litho)))
    _flow_txt = (_NODATA if pd.isna(r.get("flow_reaches_river"))
                 else ((T("у реки: разлив сразу в воду", "at the river: spill goes straight into water")
                        if r.get("flow_dist_m") < 100
                        else T(f"{_fmt(r.get('flow_dist_m'))} м до реки", f"{_fmt(r.get('flow_dist_m'))} m to river"))
                        if r.get("flow_reaches_river") == 1
                       else T("до реки в пределах 5 км не доходит", "does not reach a river within 5 km")))
    _subst = r.get("substance")
    _rows = [
        (T("Вещество в трубе", "Pipeline product"),
         _fmt(substance_label(_subst) if isinstance(_subst, str) else _subst, "{}"), "OpenStreetMap"),
        (T("Расстояние до реки, м", "Distance to river, m"), _fmt(r.get("dist_to_river_m")), "OpenStreetMap"),
        (T("Расстояние до болота, м", "Distance to wetland, m"), _fmt(r.get("dist_to_wetland_m")), "OpenStreetMap"),
        (T("Расстояние до дороги, м", "Distance to road, m"), _fmt(r.get("dist_to_road_m")), "OpenStreetMap"),
        (T("Пересечений дорог и просек", "Road and clearing crossings"), _fmt(r.get("road_crossings")), "OpenStreetMap"),
        (T("Уклон рельефа, град.", "Terrain slope, deg."), _fmt(r.get("slope_deg"), "{:.1f}"),
         T("Copernicus DEM 30 м", "Copernicus DEM 30 m")),
        (T("Путь разлива по рельефу", "Spill path over terrain"), _flow_txt,
         T("Copernicus DEM, модель", "Copernicus DEM, model")),
        (T("pH грунта на глубине 60–100 см", "Soil pH at 60–100 cm depth"), _fmt(r.get("soil_ph"), "{:.1f}"),
         T("ISRIC SoilGrids 250 м", "ISRIC SoilGrids 250 m")),
        (T("Глина, %", "Clay, %"), _fmt(r.get("soil_clay_pct")), T("ISRIC SoilGrids 250 м", "ISRIC SoilGrids 250 m")),
        (T("Органический углерод, г/кг", "Organic carbon, g/kg"), _fmt(r.get("soil_soc_g_kg")),
         T("ISRIC SoilGrids 250 м", "ISRIC SoilGrids 250 m")),
        (T("Вероятность многолетней мерзлоты", "Permafrost probability"), _fmt(r.get("permafrost_prob"), "{:.0%}"),
         "Obu et al. 2018"),
        (T("Оползневая опасность, класс 1–5", "Landslide hazard, class 1–5"), _fmt(r.get("landslide_raw")),
         T("NASA, глобальная карта", "NASA, global map")),
        (T("Карст, индекс 0–1", "Karst, index 0–1"), _fmt(r.get("karst_index"), "{:.2f}"), "WOKAM"),
        (T("Горные породы", "Rock type"), _litho_txt, "GLiM v1.1"),
        (T("NDWI (вода и заболоченность)", "NDWI (water and wetness)"), _fmt(r.get("satellite_ndwi"), "{:.2f}"),
         T("Sentinel-2 L2A, лето 2026", "Sentinel-2 L2A, summer 2026")),
    ]
    with st.expander(T("Исходные данные по участку (из чего посчитан индекс)",
                       "Input data for the segment (what the index is computed from)")):
        st.caption(T("Значения, из которых посчитан индекс: их можно сверить с вашими данными.",
                     "The values the index was computed from: you can check them against your own data."))
        st.dataframe(pd.DataFrame(_rows, columns=[T("Параметр", "Parameter"), T("Значение", "Value"),
                                                  T("Источник", "Source")]), hide_index=True)

    st.subheader(T("Отчёт по участку", "Segment report"))
    st.caption(T("PDF на 2 страницы: сводка, схема участка, причины и исходные данные. Можно приложить к заданию на обход.",
                 "A 2-page PDF: summary, segment sketch, reasons and input data. Can be attached to an inspection order."))
    if st.button(T("Подготовить PDF-отчёт", "Prepare PDF report"), key="pdf_make"):
        try:
            _bx = r.geometry.bounds
            _same = df[df["region"] == r["region"]]
            _near = _same.cx[_bx[0] - 0.04:_bx[2] + 0.04, _bx[1] - 0.04:_bx[3] + 0.04]
            _near = _near[_near["segment_id"] != sel]
            _nl = {}
            for _g, _c in zip(_near.geometry, _near["risk_class"]):
                _nl.setdefault(_c, []).extend(geom_parts(_g))
            _fp = load_paths()
            _fl = []
            if _fp is not None:
                for _g in _fp.loc[_fp["segment_id"] == sel, "geometry"]:
                    _fl.extend(geom_parts(_g))
            if EN:
                _limits = ["The index is relative: it compares segments within one area and is not a probability "
                           "of failure.",
                           "Factor weights are expert-set; no validation against real incidents has been done yet.",
                           "Routes come from OpenStreetMap and may be incomplete or inaccurate.",
                           "The spill path follows the steepest descent over terrain; leak volume, oil viscosity, "
                           "snow, ice, ditches and embankments are not taken into account."]
            else:
                _limits = ["Индекс относительный: он сравнивает участки внутри одной территории и не является "
                           "вероятностью аварии.",
                           "Веса факторов экспертные; проверка на реальных авариях пока не проводилась.",
                           "Трассы взяты из OpenStreetMap и могут быть неполными или неточными.",
                           "Путь разлива построен по рельефу по самому крутому спуску; объём утечки, вязкость нефти, "
                           "снег, лёд, канавы и насыпи не учтены."]
            if OPEN:
                _limits.append(T("Параметры самой трубы (возраст, давление, ЭХЗ, коррозия, ВТД) в расчёт не входят: "
                                 "они есть только у оператора.",
                                 "The pipe's own parameters (age, pressure, cathodic protection, corrosion, in-line "
                                 "inspection) are not included: only the operator has them."))
            if has_demo:
                _limits.append(T("ДЕМО: возраст, давление, ЭХЗ и результаты ВТД в этом расчёте вымышленные.",
                                 "DEMO: age, pressure, cathodic protection and in-line inspection results here are fictional."))
            _info = {"segment_id": sel, "region": region_label(r["region"]), "risk_class": r["risk_class"],
                     "risk": r["risk"], "P": r["P"], "C": r["C"], "data_quality": r["data_quality"],
                     "level_p": int(r["level_p"]), "level_c": int(r["level_c"]),
                     "reasons_p": r["reasons_p"], "reasons_c": r["reasons_c"],
                     "mode_text": T("Режим расчёта: ", "Calculation mode: ") + mode}
            _pdf = report.build_report(_info, CP.iloc[pos], CC.iloc[pos], ALL_LABELS, _rows, geom_parts(r.geometry),
                                       [(v, k) for k, v in _nl.items()], _fl, CLASS_COLORS, ROOT / "assets", _limits,
                                       lang=LANG)
            st.session_state["pdf_ready"] = (sel, LANG, _pdf)
        except Exception as e:
            st.error(T(f"Не удалось собрать отчёт: {e}", f"Could not build the report: {e}"))
    _ready = st.session_state.get("pdf_ready")
    if _ready and _ready[0] == sel and _ready[1] == LANG:
        st.download_button(T("Скачать PDF-отчёт", "Download PDF report"), _ready[2], file_name=f"TerraTrace_{sel}.pdf",
                           mime="application/pdf", key="pdf_dl")

# ------------------------------------------------------------------ методика
with tab_info:
    st.markdown("""
**Logic.** Risk index = P × C / 100, where
**P is the probability of failure** (pipe condition + external threats to integrity),
**C is the severity of consequences** for the environment (proximity to rivers and wetlands, wetness of the terrain from satellite).
Risk classes come from a 5×5 matrix (P and C levels). Levels: 1 up to 20, 2 up to 40, 3 up to 60, 4 up to 80, 5 above.
In "open data only" mode the P thresholds are compressed by 0.6 (12 / 24 / 36 / 48): without pipe records
P does not rise above ~40–45, and with the usual thresholds the "high" and "critical" classes would always be empty.

**If a factor has no data**, it is not treated as zero: the factor is excluded and the remaining weights are renormalised.
Each segment shows **data confidence**: the share of weights backed by real data rather than assumptions.
In "open data only" mode this is the share of open layers available for the segment (pipe records are not used or counted).

| Group | Factor | Source | How it is computed |
|---|---|---|---|
| P | Age | Pipe records | age / 25 years, maximum above 25 (in Alberta spill data the risk does not grow further) |
| P | Pressure | Pipe records | operating pressure / MAOP if MAOP is in the records; otherwise pressure / 10 MPa. Weight cut from 8 to 4 after the Alberta check |
| P | Cathodic protection, inspection, corrosion, incidents, repairs | Pipe records (assumptions for now) | Normalised to 0–1 |
| P | Roads / clearings | OpenStreetMap | 1 at a crossing, then linearly down to 0 at 300 m |
| P | Terrain slope | Copernicus DEM 30 m | slope / 12° (river proximity is counted only in C, to avoid counting it twice) |
| P | Soil corrosivity | SoilGrids 250 m, depth 60–100 cm | 50% acidity (pH < 6.5), 25% clay, 25% organic matter/peat |
| P | Permafrost | Obu et al. 2018 (1 km) | permafrost probability 0–1 |
| P | Landslides | NASA, global map (5 classes) | class 1 → 0, class 5 → 1; value 0 = "no data" (factor excluded) |
| P | Karst | karst map (polygons) | 1 inside, 0 beyond 2 km |
| P | Rock type | GLiM v1.1 (Hartmann, Moosdorf 2012), scale about 1:3,750,000 | score by rock type (expert table, not calibrated) |
| P | In-line inspection (ILI) | Operator records / ILI | 70% defect depth (up to 60% of wall), 30% number of defects |
| C | Proximity to river | OpenStreetMap | 1 right next to it, 0 at 1000 m |
| C | Proximity to wetland | OpenStreetMap | 1 right next to it, 0 at 500 m |
| C | Spill path to river | Copernicus DEM, terrain flow model | 1 if the flow is right at the river, 0 if the path is ≥ 5 km or never reaches a river |
| C | Water and wetness | Sentinel-2 L2A, NDWI (green and near-infrared bands) | Absolute scale: NDWI −0.7 → 0, NDWI 0 → 1 (thresholds are indicative) |

**Limitations (honestly).**
- This is a relative index for prioritising inspections, not a probability of failure. The weights are expert-set. Age and pressure were checked against 1,004 real spills on Alberta oil pipelines (regulator AER, since 2010) and adjusted; the other weights are not calibrated on incident history. Alberta is not Russia: this is a hint, not a calibration for our pipes.
- Pipe parameters (age, pressure, cathodic protection, etc.) are not in open data; for now they are set by assumptions.
- Sentinel-2 is processed at a 150 m step and averaged around each segment: a coarse estimate for a pipeline corridor. NDWI thresholds are indicative.
- Geological layers are included only when their data is connected (see the "Geology" tab); the soil corrosivity index is expert-set. SoilGrids has no salinity or soil resistivity: those need regional data.
- GLiM lithology is small-scale: for a pipeline corridor it is a general geological background, not local geology; on flat land it barely distinguishes segments.
- In-line inspection and electrometry are demo only (if passport_demo.csv is loaded): real data exists only at the operator.
- "Open data only" mode: pipe-record factors are excluded and external factor weights renormalised. It is an honest picture of what can be seen without operator data, but not a full risk assessment.
- Robustness of the ranking to weights is checked on the "Potentially hazardous sections" tab: 200 recomputations with random weights (±50%) and removing each factor in turn. This shows which segments stay at the top under any reasonable weights, but does not replace calibration on real incidents.
- Risk classes use fixed thresholds on an uncalibrated scale: the distribution across classes is a property of the weights, not proof of danger.
- Not included: ground deformation (InSAR, Sentinel-1), leak volume and viscosity, seismicity.
""" if EN else """
**Логика.** Индекс риска = P × C / 100, где
**P — вероятность отказа** (состояние трубы + внешние угрозы целостности),
**C — тяжесть последствий** для окружающей среды (близость рек и болот, заболоченность территории по спутнику).
Классы риска определяются по матрице 5×5 (уровни P и C). Уровни: 1 до 20, 2 до 40, 3 до 60, 4 до 80, 5 выше.
В режиме «только открытые данные» пороги для P сжаты в 0,6 раза (12 / 24 / 36 / 48): без паспорта трубы
P не поднимается выше ~40–45, и с обычными порогами классы «высокий» и «критический» были бы всегда пустыми.

**Если данных по фактору нет**, он не считается нулём: фактор исключается, веса остальных пересчитываются.
Для каждого сегмента показана **достоверность данных** — доля весов, опирающаяся на реальные данные, а не на допущения.
В режиме «только открытые данные» это доля открытых слоёв, которые есть у сегмента (паспорт трубы не используется и не учитывается).

| Группа | Фактор | Источник | Как считается |
|---|---|---|---|
| P | Возраст | Паспорт трубы | возраст / 25 лет, старше 25 — максимум (по разливам Альберты риск дальше не растёт) |
| P | Давление | Паспорт трубы | рабочее давление / MAOP, если MAOP есть в паспорте; иначе давление / 10 МПа. Вес снижен с 8 до 4 по проверке на Альберте |
| P | ЭХЗ, обследование, коррозия, аварии, ремонты | Паспорт трубы (сейчас допущения) | Нормировка в 0–1 |
| P | Дороги / просеки | OpenStreetMap | 1 при пересечении, затем линейно до 0 на 300 м |
| P | Уклон рельефа | Copernicus DEM 30 м | уклон / 12° (близость реки учтена только в C, чтобы не считать её дважды) |
| P | Агрессивность грунта | SoilGrids 250 м, глубина 60–100 см | 50% кислотность (pH < 6,5), 25% глина, 25% органика/торф |
| P | Мерзлота | Obu et al. 2018 (1 км) | вероятность мерзлоты 0–1 |
| P | Оползни | NASA, глобальная карта (5 классов) | класс 1 → 0, класс 5 → 1; значение 0 = «нет данных» (фактор исключается) |
| P | Карст | карта карста (полигоны) | 1 внутри, 0 дальше 2 км |
| P | Породы | GLiM v1.1 (Hartmann, Moosdorf 2012), масштаб около 1:3 750 000 | оценка по типу породы (экспертная таблица, не откалибрована) |
| P | ВТД | Паспорт / ВТД оператора | 70% глубина дефекта (до 60% стенки), 30% число дефектов |
| C | Близость реки | OpenStreetMap | 1 вплотную, 0 на 1000 м |
| C | Близость болота | OpenStreetMap | 1 вплотную, 0 на 500 м |
| C | Путь разлива до реки | Copernicus DEM, расчёт по рельефу | 1 если поток сразу у реки, 0 при пути ≥ 5 км или если до реки не доходит |
| C | Вода и заболоченность | Sentinel-2 L2A, NDWI (зелёный и ближний ИК каналы) | Абсолютная шкала: NDWI −0,7 → 0, NDWI 0 → 1 (пороги ориентировочные) |

**Ограничения (честно).**
- Это относительный индекс для приоритизации инспекций, а не вероятность аварии. Веса экспертные. Возраст и давление проверены на 1 004 реальных разливах на нефтепроводах Альберты (регулятор AER, с 2010 года) и поправлены; остальные веса по истории инцидентов не откалиброваны. Альберта — не Россия: это подсказка, а не калибровка под наши трубы.
- Параметры трубы (возраст, давление, ЭХЗ и др.) в открытых данных отсутствуют; пока они заданы допущениями.
- Sentinel-2 обработан с шагом 150 м и усреднён по окрестности сегмента: для коридора трубы это грубая оценка. Пороги NDWI ориентировочные.
- Геологические слои включаются только если их данные подключены (см. вкладку «Геология»); индекс агрессивности грунта экспертный. В SoilGrids нет засолённости и УЭС: для них нужны региональные данные.
- Литология GLiM мелкомасштабная: для коридора трубы это общий геологический фон, а не локальная геология; на равнине она почти не различает участки.
- ВТД и электрометрия пока демонстрационные (если загружен passport_demo.csv) — реальные данные есть только у оператора.
- Режим «Только открытые данные»: факторы паспорта трубы исключены, веса внешних факторов пересчитаны. Это честная картина того, что видно без данных оператора, но не полная оценка риска.
- Устойчивость рейтинга к весам проверяется на вкладке «Потенциально опасные участки»: 200 пересчётов со случайными весами (±50%) и удаление каждого фактора по очереди. Это показывает, какие участки в топе при любых разумных весах, но не заменяет калибровку по реальным авариям.
- Классы риска определяются фиксированными порогами на неоткалиброванной шкале: распределение по классам — свойство весов, а не доказательство опасности.
- Не учтены: смещения поверхности (InSAR, Sentinel-1), объём и вязкость утечки, сейсмика.
""")

st.markdown('<div class="tt-footer">'
            + T('TerraTrace · демонстрационная версия · данные: OpenStreetMap, Copernicus (Sentinel-2, DEM GLO-30), '
                'SoilGrids, GLiM, NASA, WOKAM, Obu et al. 2018 · веса модели экспертные, проверка на реальных авариях пока не проводилась',
                'TerraTrace · demo version · data: OpenStreetMap, Copernicus (Sentinel-2, DEM GLO-30), '
                'SoilGrids, GLiM, NASA, WOKAM, Obu et al. 2018 · model weights are expert-set, not yet validated against real incidents')
            + '</div>', unsafe_allow_html=True)