import base64
import io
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
button[role="tab"][aria-selected="true"] p {color: var(--tt-lime) !important;}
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
ROOT = Path(__file__).parent
DATA = ROOT / "analyzed_segments.geojson"
REGION_NAMES = {"komi": "Коми", "perm": "Пермь", "usinsk": "Усинск"}
NOW_YEAR = datetime.now().year

DARK_TILES = "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png"
OSM_TILES = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
ESRI_TILES = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"


def make_map(default="dark", max_zoom=18):
    """Карта с тремя подложками: тёмная, обычная (OSM), спутник. Первая в списке показывается по умолчанию.
    max_zoom — потолок приближения (у спутника Esri дальше определённого масштаба серый фон «нет данных»)."""
    m = folium.Map(tiles=None, max_zoom=max_zoom)
    # Убираем флаг в подписи «Leaflet» (подписи OpenStreetMap, CARTO и Esri остаются: их требует лицензия)
    m.get_root().header.add_child(folium.Element("<style>.leaflet-attribution-flag {display: none !important;}</style>"))
    layers = {
        "dark": ("Тёмная карта", DARK_TILES, "© OpenStreetMap contributors © CARTO"),
        "osm": ("Карта OSM", OSM_TILES, "© OpenStreetMap contributors"),
        "sat": ("Спутник (Esri)", ESRI_TILES, "Esri World Imagery"),
    }
    for key in [default] + [k for k in layers if k != default]:
        name, url, attr = layers[key]
        folium.TileLayer(url, attr=attr, name=name, overlay=False, control=True,
                          max_zoom=max_zoom, max_native_zoom=min(max_zoom, 18)).add_to(m)
    return m


@st.cache_data
def hero_html():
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
            '<h1>Карта приоритетов <span>инспекции</span></h1><div class="tt-rule"></div>'
            '<p class="tt-sub">Где проверять нефтепроводы в первую очередь и почему: открытые данные, спутники Sentinel, рельеф и геология</p>'
            '</div>')

CLASS_COLORS = {"низкий": "#3DDC84", "средний": "#FFD93D", "высокий": "#FF9F43", "критический": "#FF4D4D"}
LEVEL_COLORS = {1: "#3DDC84", 2: "#A8E063", 3: "#FFD93D", 4: "#FF9F43", 5: "#FF4D4D"}
ALL_LABELS = {**scoring.P_LABELS, **scoring.C_LABELS}
PASSPORT_COLS = ["pipe_age", "pressure_mpa", "maop_mpa", "last_inspection_year", "ecp_flag",
                 "corrosion_rate_mm_year", "incidents_count", "repairs_count",
                 "vtd_defect_count", "vtd_max_depth_pct", "vtd_main_type", "is_demo"]
GEO_LAYERS = {
    "Коррозионная агрессивность грунта": "soil_corrosivity",
    "Вероятность мерзлоты": "permafrost_prob",
    "Оползневая опасность": "landslide_index",
    "Карст": "karst_index",
    "Геологическая чувствительность (породы, GLiM)": "lithology_risk",
}


def region_label(r):
    return REGION_NAMES.get(r, r)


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
            parts.append(part)
    return gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=4326)


@st.cache_data(show_spinner="Проверяем устойчивость рейтинга к весам…")
def stability_for(seg_table, defaults, w_p, w_c, now_year, open_only, top_n):
    """Анализ чувствительности для одной территории (кэшируется: пересчёт только при смене весов или данных)."""
    return sensitivity.analyze(seg_table, defaults, w_p, w_c, now_year, open_only, top_n=top_n)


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
    st.error("Не найден analyzed_segments.geojson рядом с app.py")
    st.stop()
g = load()
if g["segment_id"].duplicated().any():
    st.error(f"В данных {int(g['segment_id'].duplicated().sum())} повторяющихся номеров сегментов. "
             f"Запустите fix_ids.py.")
    st.stop()

# ------------------------------------------------------------------ боковая панель
_logo = next((p for p in (ROOT / "assets" / "logo.png", ROOT / "assets" / "logo.jpg") if p.exists()), None)
if _logo:
    st.sidebar.image(str(_logo))
else:
    st.sidebar.markdown('<div class="tt-brand">Terra<span>Trace</span></div>', unsafe_allow_html=True)
st.sidebar.caption("Приоритизация инспекций трубопроводов: вероятность отказа × тяжесть последствий для среды")
if "substance" in g.columns:
    _subs = sorted(g["substance"].dropna().unique())
    _pick = sidebar_checks("Вещество в трубе", _subs, [s for s in _subs if s != "газ"], key="sub",
                           help="Газ скрыт по умолчанию: при утечке газа нефтяного разлива нет.")
    g = g[g["substance"].isin(_pick) | g["substance"].isna()].reset_index(drop=True)
    if len(g) == 0:
        st.warning("Выберите хотя бы одно вещество в боковой панели.")
        st.stop()
_regions = sorted(g["region"].dropna().unique())
if len(_regions) > 1:
    _sel = sidebar_checks("Территории", _regions, _regions, fmt=region_label, key="reg")
    g = g[g["region"].isin(_sel)].reset_index(drop=True)
    if len(g) == 0:
        st.warning("Выберите хотя бы одну территорию в боковой панели.")
        st.stop()

mode = st.sidebar.radio("Внутренние данные трубы",
                        ["Только открытые данные (без паспорта трубы)", "Демо-паспорт (вымышленные данные)",
                         "Симуляция (ползунки)", "Паспорт трубы (CSV / Excel)"],
                        help="В первом режиме возраст, давление, ЭХЗ, коррозия, ремонты, аварии и ВТД не "
                             "используются вовсе: рейтинг строится только на открытых данных.")
OPEN = mode.startswith("Только")
if OPEN:
    defaults = {"pipe_age": 25, "pressure_mpa": 5.5, "ecp_flag": True, "last_inspection_year": NOW_YEAR - 5}
else:
    st.sidebar.markdown("**Допущения" + (" для сегментов без паспорта" if mode.startswith(("Паспорт", "Демо")) else "") + "**")
    d_age = st.sidebar.slider("Возраст трубы, лет", 0, 60, 25)
    d_pres = st.sidebar.slider("Рабочее давление, МПа", 1.0, 10.0, 5.5, 0.1)
    d_ecp = st.sidebar.checkbox("Есть электрохимзащита (ЭХЗ)", value=True)
    d_insp = st.sidebar.slider("Год последнего обследования", 2000, NOW_YEAR, NOW_YEAR - 5)
    defaults = {"pipe_age": d_age, "pressure_mpa": d_pres, "ecp_flag": d_ecp, "last_inspection_year": d_insp}

passport = None

if mode.startswith("Демо"):
    _demo = ROOT / "passport_demo.csv"
    if _demo.exists():
        passport = pd.read_csv(_demo, sep=None, engine="python")
        passport.columns = [str(c).replace("\ufeff", "").strip().lower() for c in passport.columns]
    else:
        st.sidebar.error("Файл passport_demo.csv не найден рядом с app.py. Запустите: python 5_demo_passport.py")

if mode.startswith("Паспорт"):
    template = pd.DataFrame({
        "segment_id": ["SEG-0001", "SEG-0002"], "pipe_age": [30, 12], "pressure_mpa": [6.4, 5.5],
        "maop_mpa": [7.4, 9.9], "last_inspection_year": [2019, 2023], "ecp": ["да", "нет"],
        "corrosion_rate_mm_year": [0.15, 0.05], "incidents_count": [1, 0], "repairs_count": [2, 0]})
    st.sidebar.download_button("Скачать шаблон CSV", template.to_csv(index=False, sep=";").encode("utf-8-sig"),
                               "passport_template.csv", "text/csv")
    up = st.sidebar.file_uploader("Файл паспорта", type=["csv", "xlsx", "xls"])
    if up is not None:
        try:
            passport = (pd.read_excel(up) if up.name.lower().endswith(("xlsx", "xls"))
                        else pd.read_csv(up, sep=None, engine="python"))
            passport.columns = [str(c).replace("\ufeff", "").strip().lower() for c in passport.columns]
            if "segment_id" not in passport.columns:
                st.sidebar.error("В файле нет колонки segment_id")
                passport = None
        except Exception as e:
            st.sidebar.error(f"Не удалось прочитать файл: {e}")
            passport = None
    st.sidebar.caption("Данные обрабатываются только в вашей сессии и не сохраняются на сервере.")

with st.sidebar.expander("Веса модели (экспертные)"):
    st.caption("Вероятность отказа (P)")
    w_p = {k: (v if (OPEN and k in scoring.PASSPORT_KEYS)
               else st.slider(scoring.P_LABELS[k], 0, 50, v, key=f"wp_{k}"))
           for k, v in scoring.DEFAULT_W_P.items()}
    st.caption("Тяжесть последствий (C)")
    w_c = {k: st.slider(scoring.C_LABELS[k], 0, 50, v, key=f"wc_{k}") for k, v in scoring.DEFAULT_W_C.items()}

color_mode = st.sidebar.selectbox("Раскраска карты", ["Итоговый риск (класс)", "Вероятность отказа P",
                                                      "Тяжесть последствий C"])
classes_shown = sidebar_checks("Показывать классы риска", scoring.CLASSES, scoring.CLASSES, key="cls")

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

out, CP, CC = scoring.compute(df, defaults, w_p, w_c, NOW_YEAR, open_only=OPEN)
df = df.join(out)
df["color"] = {
    "Итоговый риск (класс)": df["risk_class"].map(CLASS_COLORS),
    "Вероятность отказа P": df["level_p"].map(LEVEL_COLORS),
    "Тяжесть последствий C": df["level_c"].map(LEVEL_COLORS),
}[color_mode]

has_demo = (not OPEN and "is_demo" in df.columns
            and bool(pd.to_numeric(df["is_demo"], errors="coerce").fillna(0).gt(0).any()))

# ------------------------------------------------------------------ шапка
st.markdown(hero_html(), unsafe_allow_html=True)
if not OPEN:
    st.caption("Демонстрационный прототип. Внутренние данные трубы — допущения, пока не загружен паспорт оператора.")
_sat = [region_label(r) for r in sorted(g["region"].dropna().unique())
        if "satellite_ndwi" in g.columns and g.loc[g["region"] == r, "satellite_ndwi"].notna().any()]
_sat_txt = ", ".join(_sat) if _sat else "нет"
with st.expander("О прототипе: что здесь настоящее, а что демо"):
    st.markdown(f"""
**Настоящее (открытые данные):** трассы трубопроводов (OpenStreetMap, карта неполная), реки и болота, дороги, рельеф (Copernicus DEM), снимки Sentinel-2 (вода и заболоченность; есть для: {_sat_txt}), грунты (SoilGrids), литология (GLiM), мерзлота, оползни, карст.

**Демо (вымышленное):** возраст, давление, электрохимзащита, коррозия, ремонты, аварии и результаты внутритрубной диагностики. Такие данные есть только у оператора. Свой паспорт трубы можно загрузить в боковой панели.

**Что показывает индекс:** относительный порядок участков для приоритизации инспекций. Это не вероятность аварии и не обнаружение утечек: веса экспертные, проверки на реальных авариях пока нет.

**Какие трубы показаны:** по умолчанию нефть, нефтепродукты и трубы без указания вещества. Газ можно включить в боковой панели.
""")

if passport is not None:
    st.success(f"{'Демо-паспорт' if mode.startswith('Демо') else 'Паспорт'}: данные найдены для {matched} "
               f"из {len(df)} сегментов. Для остальных используются допущения из боковой панели.")
if has_demo:
    st.error("⚠️ ДЕМО-ДАННЫЕ: возраст, давление, ЭХЗ и результаты ВТД в этом паспорте вымышленные. "
             "Они показывают, как платформа работает с данными оператора, и не отражают реальное состояние трубы.")
avg_q = float(df["data_quality"].mean())
# В режиме открытых данных data_quality — доля открытых слоёв у сегмента, а не достоверность оценки
Q_LABEL = "Покрытие открытыми слоями" if OPEN else "Достоверность"
if not OPEN and avg_q < 50:
    st.warning(f"Достоверность данных низкая (в среднем {avg_q:.0f}%): большая часть внутренних параметров трубы — "
               f"допущения. Ранжирование сейчас отражает в основном внешние факторы.")

if OPEN:
    _segs = f"{len(df):,}".replace(",", " ")
    st.markdown(
        '<div class="tt-status"><span class="tt-dot"></span>'
        f'Демонстрационный прототип · только открытые данные (параметры трубы не используются) · территорий: {df["region"].nunique()} · сегментов: {_segs} · '
        f'спутниковый слой (Sentinel-2): {_sat_txt}</div>', unsafe_allow_html=True)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Сегментов", f"{len(df):,}".replace(",", " "))
c2.metric("Критический класс", int((df["risk_class"] == "критический").sum()),
          help="Класс по матрице 5×5: критический, когда и вероятность отказа, и тяжесть последствий высокие.")
c3.metric("Высокий класс", int((df["risk_class"] == "высокий").sum()))
c4.metric("Макс. индекс риска", f"{df['risk'].max():.0f}",
          help="Индекс = P × C / 100, шкала относительная: 100 означало бы максимум вероятности и максимум последствий одновременно.")
c5.metric("Покрытие открытыми слоями" if OPEN else "Покрытие данными", f"{avg_q:.0f}%",
          help=("Какая доля открытых слоёв (дороги, рельеф, грунт, геология, реки, болота, спутник) есть у сегментов. "
                "Паспорт трубы в этом режиме не используется и сюда не входит." if OPEN else
                "Доля полной модели, покрытая реальными данными, а не допущениями."))

tab_map, tab_matrix, tab_geo, tab_flow, tab_top, tab_info = st.tabs(
    ["Карта", "Матрица риска", "Геология", "Сток разлива", "Топ-20 для обхода", "Методика и ограничения"])

# ------------------------------------------------------------------ карта
with tab_map:
    view = df.loc[df["risk_class"].isin(classes_shown),
                  ["segment_id", "risk_class", "risk", "P", "C", "data_quality", "reasons_p", "reasons_c",
                   "color", "geometry"]]
    _focus = st.radio("Показать на карте", ["Все территории"] + sorted(df["region"].unique()),
                      index=1 if df["region"].nunique() > 1 else 0, horizontal=True,
                      format_func=region_label)
    _sub = df if _focus == "Все территории" else df[df["region"] == _focus]
    b = _sub.total_bounds
    m = make_map("dark")
    m.fit_bounds([[b[1], b[0]], [b[3], b[2]]])

    if len(view):
        folium.GeoJson(
            view,
            name="Сегменты трубопровода",
            style_function=lambda ft: {"color": ft["properties"]["color"], "weight": 5, "opacity": 0.9},
            highlight_function=lambda ft: {"weight": 9, "opacity": 1},
            tooltip=folium.GeoJsonTooltip(
                fields=["segment_id", "risk_class", "risk", "P", "C", "data_quality", "reasons_p", "reasons_c"],
                aliases=["Сегмент", "Класс", "Индекс риска", "Вероятность P", "Последствия C",
                         f"{Q_LABEL}, %", "Причины (P)", "Причины (C)"]),
        ).add_to(m)
    folium.LayerControl().add_to(m)
    st_folium(m, height=640, use_container_width=True, returned_objects=[])
    _lg = "".join(f'<span class="tt-leg"><i style="background:{CLASS_COLORS[c]}"></i>{c}</span>'
                  for c in ["критический", "высокий", "средний", "низкий"])
    st.markdown(f'<div>{_lg}<span class="tt-hint">Наведите курсор на участок, чтобы увидеть причины. '
                f'Подложку (тёмная, OSM, спутник) можно переключить в меню слоёв справа вверху.</span></div>',
                unsafe_allow_html=True)

# ------------------------------------------------------------------ матрица
with tab_matrix:
    st.markdown("**Сколько сегментов попадает в каждую ячейку** (вероятность отказа × тяжесть последствий, "
                "уровни 1–5)")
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
    st.caption("Ось X — вероятность отказа (P1 низкая → P5 высокая). Ось Y — тяжесть последствий для окружающей среды.")

# ------------------------------------------------------------------ геология
with tab_geo:
    st.markdown("Геологические слои — **внешние причины коррозии и механических повреждений**. "
                "Выбирайте слой и смотрите, какие участки трассы он подсвечивает.")
    cov = []
    for name, col_name in GEO_LAYERS.items():
        n_ok = int(df[col_name].notna().sum()) if col_name in df.columns else 0
        cov.append({"Слой": name, "Сегментов с данными": n_ok, "Покрытие, %": round(100 * n_ok / len(df))})
    st.dataframe(pd.DataFrame(cov), hide_index=True)
    avail = [k for k, c in GEO_LAYERS.items() if c in df.columns and df[c].notna().any()]
    if not avail:
        st.info("Геологических данных пока нет. Запустите в терминале: python 4_geology.py")
    else:
        layer = st.selectbox("Слой", avail)
        col = GEO_LAYERS[layer]
        gv = df[["segment_id", col, "geometry"]].copy()
        gv["color"] = ["#9e9e9e" if pd.isna(v) else LEVEL_COLORS[int(np.digitize(v, [.2, .4, .6, .8])) + 1]
                       for v in gv[col]]
        gv[col] = gv[col].round(2)
        bb = _sub.total_bounds
        mg = make_map("osm")
        mg.fit_bounds([[bb[1], bb[0]], [bb[3], bb[2]]])
        folium.GeoJson(gv, style_function=lambda ft: {"color": ft["properties"]["color"], "weight": 5, "opacity": 0.9},
                       tooltip=folium.GeoJsonTooltip(fields=["segment_id", col], aliases=["Сегмент", layer])).add_to(mg)
        folium.LayerControl().add_to(mg)
        st_folium(mg, height=560, use_container_width=True, returned_objects=[], key="geo_map")
        st.caption("🟥 высокая опасность  🟩 низкая  ⬜ нет данных. Шкала 0–1: чем выше, тем сильнее фактор "
                   "повышает вероятность отказа.")
    if "geology_sources" in df.columns:
        _src = [s for s in df["geology_sources"].dropna().unique() if s != "нет"]
        if _src:
            st.caption("Источники (по территориям): " + " | ".join(_src))

# ------------------------------------------------------------------ сток разлива
with tab_flow:
    st.markdown("**Куда потечёт нефть при утечке.** По рельефу (Copernicus DEM) для каждого сегмента строится путь "
                "самого крутого спуска и проверяется, дойдёт ли поток до реки. Чем короче путь до воды, "
                "тем тяжелее последствия.")
    if "flow_reaches_river" not in df.columns or not df["flow_reaches_river"].notna().any():
        st.info("Данных стока пока нет. Запустите в терминале: python 6_hydrology.py")
    else:
        _fr = st.radio("Территория", sorted(df["region"].unique()), horizontal=True,
                       format_func=region_label, key="flow_region")
        _fd = df[df["region"] == _fr]
        n_ok = int(_fd["flow_reaches_river"].fillna(0).sum())
        a1, a2, a3 = st.columns(3)
        a1.metric("Разлив доходит до реки", f"{n_ok} из {len(_fd)}")
        near = _fd.loc[_fd["flow_reaches_river"] == 1, "flow_dist_m"]
        a2.metric("Медианный путь до реки", f"{near.median():.0f} м" if len(near) else "—")
        a3.metric("Путь проходит по болоту", int(_fd["flow_via_wetland"].fillna(0).sum()))

        fp = load_paths()
        _cand = _fd[(_fd["flow_reaches_river"] == 1) & (_fd["flow_dist_m"] >= 100)]
        if len(_cand) == 0:
            _cand = _fd
        ids = _cand.nlargest(20, "risk")["segment_id"].tolist()
        sid = st.selectbox("Сегмент (топ-20 по риску, где поток стекает к реке)", ids, key="flow_sel")
        one = df[df["segment_id"] == sid]
        r1 = one.iloc[0]
        if pd.isna(r1["flow_reaches_river"]):
            st.write(f"**{sid}:** путь разлива для этого сегмента не рассчитан (нет данных рельефа).")
        elif r1["flow_reaches_river"] == 1 and r1["flow_dist_m"] < 100:
            st.write(f"**{sid}:** участок пересекает реку или проходит вплотную к ней "
                     f"(до воды {r1['flow_dist_m']:.0f} м). Путь разлива по рельефу здесь не строится: "
                     f"это переход через водную преграду.")
        elif r1["flow_reaches_river"] == 1:
            st.write(f"**{sid}:** по модели разлив дойдёт до реки примерно за **{r1['flow_dist_m']:.0f} м**"
                     + (", проходя по болоту." if r1["flow_via_wetland"] == 1 else "."))
        else:
            st.write(f"**{sid}:** до реки в пределах 5 км поток не доходит"
                     + (" (стекает в болото)." if r1["flow_via_wetland"] == 1 else "."))
        mf = make_map("osm", max_zoom=16)   # дальше 16 у спутника Esri серый фон: приближение ограничено
        folium.GeoJson(one[["segment_id", "geometry"]],
                       style_function=lambda ft: {"color": "#d73027", "weight": 6}).add_to(mf)
        bds = list(one.total_bounds)
        if fp is not None:
            pth = fp[fp["segment_id"] == sid]
            if len(pth):
                folium.GeoJson(pth[["segment_id", "geometry"]],
                               style_function=lambda ft: {"color": "#1f78b4", "weight": 4, "dashArray": "6"}).add_to(mf)
                pb = pth.total_bounds
                bds = [min(bds[0], pb[0]), min(bds[1], pb[1]), max(bds[2], pb[2]), max(bds[3], pb[3])]
        mf.fit_bounds([[bds[1], bds[0]], [bds[3], bds[2]]], padding=(30, 30))
        folium.LayerControl().add_to(mf)
        st_folium(mf, height=520, use_container_width=True, returned_objects=[], key="flow_map")
        st.caption("🟥 сегмент трубы, 🔵 пунктир — модельный путь разлива. Упрощённая модель: не учитывает объём "
                   "утечки, вязкость нефти, снег и лёд, канавы и насыпи. Для каждого километра проверяются 5 точек вдоль "
                   "сегмента, берётся самый короткий путь до реки (оценка «с запасом»). Рельеф усреднён до сетки около 90 м.")

# ------------------------------------------------------------------ топ-20
with tab_top:
    _tr = st.radio("Территория для рейтинга", sorted(df["region"].unique()), horizontal=True,
                   format_func=region_label, key="top_region")
    st.caption("Рейтинг строится внутри одной территории: набор доступных слоёв у территорий разный, "
               "поэтому индексы разных территорий напрямую не сравниваются.")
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
    # «Верхушка» = столько самых рискованных сегментов, сколько понадобилось, чтобы собрать этот топ-20.
    _reg_df = df[df["region"] == _tr]
    _depth = int(_reg_df["risk"].rank(ascending=False, method="max").loc[top.index].max())
    _stab = stability_for(pd.DataFrame(_reg_df.drop(columns="geometry")), defaults, w_p, w_c, NOW_YEAR, OPEN,
                          max(20, _depth))
    _ps = _stab["per_segment"]
    top["stab_share"] = _ps.loc[top.index, "in_top_share"]
    top["устойчивость"] = [f"{lab} ({sh:.0%})" for lab, sh in
                           zip(_ps.loc[top.index, "stability"], top["stab_share"])]
    top["держится_на"] = _ps.loc[top.index, "depends_on"].replace("", "—")
    top["матрица"] = [f"P{lp} × C{lc}" for lp, lc in zip(top["level_p"], top["level_c"])]
    _mid = top.geometry.representative_point()
    top["lat"], top["lon"] = _mid.y.round(6), _mid.x.round(6)
    top["yandex_maps"] = [f"https://yandex.ru/maps/?pt={lo},{la}&z=15&l=sat,skl"
                          for la, lo in zip(top["lat"], top["lon"])]
    out_t = top[["segment_id", "n_seg", "lat", "lon", "risk", "risk_class", "матрица", "P", "C", "data_quality",
                 "reasons_p", "reasons_c", "устойчивость", "держится_на", "yandex_maps"]].rename(columns={
                     "n_seg": "сегментов_рядом", "risk": "индекс_риска", "risk_class": "класс", "data_quality": ("покрытие_открытыми_слоями_%" if OPEN else "достоверность_%"),
                     "reasons_p": "причины_вероятность", "reasons_c": "причины_последствия"})
    if has_demo:
        st.warning("Демо: причины, связанные с возрастом, ЭХЗ, коррозией и ВТД, основаны на вымышленных "
                   "данных паспорта.")
    st.dataframe(out_t[["segment_id", "сегментов_рядом", "индекс_риска", "класс", "матрица", "P", "C", "устойчивость",
                        "держится_на", "причины_вероятность", "причины_последствия", "yandex_maps"]], hide_index=True,
                 column_config={"yandex_maps": st.column_config.LinkColumn("Карта", display_text="открыть"),
                                "устойчивость": st.column_config.TextColumn(
                                    "Устойчивость к весам",
                                    help="В какой доле из 200 сценариев со случайными весами (каждый вес ±50%) "
                                         "участок остаётся в верхушке рейтинга."),
                                "держится_на": st.column_config.TextColumn(
                                    "Держится на факторе",
                                    help="Если убрать этот фактор из модели, участок выпадает из верхушки рейтинга."),
                                "причины_вероятность": st.column_config.TextColumn("Причины (вероятность)", width="large"),
                                "причины_последствия": st.column_config.TextColumn("Причины (последствия)", width="large")})
    st.caption("Соседние километры с высоким индексом объединены: показан самый рискованный сегмент, "
               "в колонке «сегментов_рядом» — сколько сегментов из 10% самых рискованных лежат рядом (в пределах 300 м). "
               f"Координаты и {Q_LABEL.lower()} — в файлах CSV и Excel. "
               "Порядок — по индексу риска (P × C / 100), а класс — по ячейке матрицы 5×5 (уровни P и C): "
               "участок с P или C чуть ниже порога уровня может стоять выше по индексу, но получить класс ниже.")

    with st.expander("Насколько рейтинг зависит от весов"):
        _sm, _n = _stab["summary"], _stab["top_n"]
        _cnt_lab = top["stab_share"].map(sensitivity.stability_label).value_counts()
        st.markdown(f"""
Веса модели экспертные. Чтобы понять, не держится ли рейтинг на конкретных числах, мы пересчитали его
**{_stab['n_runs']} раз**, каждый раз меняя все веса случайно в пределах **±{_stab['spread']:.0%}** от текущих.
Верхушка рейтинга здесь — {_n} самых рискованных сегментов территории: из них собран топ-20.

- Участков в списке: {len(top)}. Устойчивы (в верхушке в 90% сценариев и чаще): **{_cnt_lab.get('устойчиво', 0)}**;
  скорее устойчивы (60–90%): **{_cnt_lab.get('скорее устойчиво', 0)}**;
  зависят от весов (реже 60%): **{_cnt_lab.get('зависит от весов', 0)}**.
- Порядок всех сегментов почти не меняется: корреляция рангов (Спирмен) {_sm['spearman_median']:.3f}
  (1 = порядок тот же).
- В типичном сценарии в верхушке остаётся {_sm['overlap_median']:.0%} исходных участков,
  в худших 5% сценариев — {_sm['overlap_p5']:.0%}.
""")
        st.caption("Что будет, если убрать один фактор целиком: сколько участков верхушки останется на месте. "
                   "Чем меньше число, тем сильнее рейтинг опирается на этот фактор.")
        _bf = _stab["by_factor"].sort_values("kept")
        st.dataframe(pd.DataFrame({
            "Фактор": _bf["label"], "Группа": _bf["group"].map({"P": "вероятность", "C": "последствия"}),
            "Остаётся в верхушке": [f"{k} из {t}" for k, t in zip(_bf["kept"], _bf["top_n"])]}),
            hide_index=True)

    d1, d2 = st.columns(2)
    d1.download_button("Скачать CSV", out_t.to_csv(index=False, sep=";").encode("utf-8-sig"),
                       "terratrace_top20.csv", "text/csv")
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        out_t.to_excel(w, index=False, sheet_name="Top20")
    d2.download_button("Скачать Excel", buf.getvalue(), "terratrace_top20.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    st.subheader("Почему участок в топе")
    sel = st.selectbox("Сегмент", top["segment_id"].tolist())
    pos = int(np.where(df["segment_id"].values == sel)[0][0])
    r = df.iloc[pos]
    _p_thr = [round(t * (scoring.P_OPEN_SCALE if OPEN else 1)) for t in scoring.LEVEL_THRESHOLDS]
    st.write(f"**{r['risk_class'].capitalize()} класс** (ячейка матрицы P{r['level_p']} × C{r['level_c']}), "
             f"индекс риска {r['risk']:.1f} "
             f"(вероятность P = {r['P']:.1f}, последствия C = {r['C']:.1f}). "
             f"{Q_LABEL + (' данных' if not OPEN else '')}: {r['data_quality']:.0f}%.")
    st.caption(f"Пороги уровней P: {' / '.join(map(str, _p_thr))}; пороги уровней C: "
               f"{' / '.join(map(str, scoring.LEVEL_THRESHOLDS))}.")
    b1, b2 = st.columns(2)
    with b1:
        st.caption("Что повышает вероятность отказа (вклад в P, баллы)")
        s = CP.iloc[pos].rename(index=ALL_LABELS)
        st.bar_chart(s[s > 0].sort_values(ascending=False))
    with b2:
        st.caption("Что повышает тяжесть последствий (вклад в C, баллы)")
        s = CC.iloc[pos].rename(index=ALL_LABELS)
        st.bar_chart(s[s > 0].sort_values(ascending=False))

    st.subheader("Исходные данные по участку")
    st.caption("Значения, из которых посчитан индекс: их можно сверить с вашими данными.")

    def _fmt(v, f="{:.0f}"):
        if v is None or pd.isna(v):
            return "нет данных"
        try:
            return f.format(float(v))
        except (TypeError, ValueError):
            return str(v)

    _litho = r.get("lithology_class")
    _litho_txt = ("нет данных" if _litho is None or pd.isna(_litho)
                  else scoring.LITHO_RU.get(str(_litho).strip().lower(), str(_litho)))
    _flow_txt = ("нет данных" if pd.isna(r.get("flow_reaches_river"))
                 else (("у реки: разлив сразу в воду" if r.get("flow_dist_m") < 100 else f"{_fmt(r.get('flow_dist_m'))} м до реки")
                        if r.get("flow_reaches_river") == 1
                       else "до реки в пределах 5 км не доходит"))
    _rows = [
        ("Вещество в трубе", _fmt(r.get("substance"), "{}"), "OpenStreetMap"),
        ("Расстояние до реки, м", _fmt(r.get("dist_to_river_m")), "OpenStreetMap"),
        ("Расстояние до болота, м", _fmt(r.get("dist_to_wetland_m")), "OpenStreetMap"),
        ("Расстояние до дороги, м", _fmt(r.get("dist_to_road_m")), "OpenStreetMap"),
        ("Пересечений дорог и просек", _fmt(r.get("road_crossings")), "OpenStreetMap"),
        ("Уклон рельефа, град.", _fmt(r.get("slope_deg"), "{:.1f}"), "Copernicus DEM 30 м"),
        ("Путь разлива по рельефу", _flow_txt, "Copernicus DEM, модель"),
        ("pH грунта на глубине 60–100 см", _fmt(r.get("soil_ph"), "{:.1f}"), "ISRIC SoilGrids 250 м"),
        ("Глина, %", _fmt(r.get("soil_clay_pct")), "ISRIC SoilGrids 250 м"),
        ("Органический углерод, г/кг", _fmt(r.get("soil_soc_g_kg")), "ISRIC SoilGrids 250 м"),
        ("Вероятность многолетней мерзлоты", _fmt(r.get("permafrost_prob"), "{:.0%}"), "Obu et al. 2018"),
        ("Оползневая опасность, класс 1–5", _fmt(r.get("landslide_raw")), "NASA, глобальная карта"),
        ("Карст, индекс 0–1", _fmt(r.get("karst_index"), "{:.2f}"), "WOKAM"),
        ("Горные породы", _litho_txt, "GLiM v1.1"),
        ("NDWI (вода и заболоченность)", _fmt(r.get("satellite_ndwi"), "{:.2f}"), "Sentinel-2 L2A, лето 2026"),
    ]
    st.dataframe(pd.DataFrame(_rows, columns=["Параметр", "Значение", "Источник"]), hide_index=True)

    st.subheader("Отчёт по участку")
    st.caption("PDF на 2 страницы: сводка, схема участка, причины и исходные данные. Можно приложить к заданию на обход.")
    if st.button("Подготовить PDF-отчёт", key="pdf_make"):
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
            _limits = ["Индекс относительный: он сравнивает участки внутри одной территории и не является "
                       "вероятностью аварии.",
                       "Веса факторов экспертные; проверка на реальных авариях пока не проводилась.",
                       "Трассы взяты из OpenStreetMap и могут быть неполными или неточными.",
                       "Путь разлива построен по рельефу по самому крутому спуску; объём утечки, вязкость нефти, "
                       "снег, лёд, канавы и насыпи не учтены."]
            if OPEN:
                _limits.append("Параметры самой трубы (возраст, давление, ЭХЗ, коррозия, ВТД) в расчёт не входят: "
                               "они есть только у оператора.")
            if has_demo:
                _limits.append("ДЕМО: возраст, давление, ЭХЗ и результаты ВТД в этом расчёте вымышленные.")
            _info = {"segment_id": sel, "region": region_label(r["region"]), "risk_class": r["risk_class"],
                     "risk": r["risk"], "P": r["P"], "C": r["C"], "data_quality": r["data_quality"],
                     "level_p": int(r["level_p"]), "level_c": int(r["level_c"]),
                     "reasons_p": r["reasons_p"], "reasons_c": r["reasons_c"], "mode_text": "Режим расчёта: " + mode}
            _pdf = report.build_report(_info, CP.iloc[pos], CC.iloc[pos], ALL_LABELS, _rows, geom_parts(r.geometry),
                                       [(v, k) for k, v in _nl.items()], _fl, CLASS_COLORS, ROOT / "assets", _limits)
            st.session_state["pdf_ready"] = (sel, _pdf)
        except Exception as e:
            st.error(f"Не удалось собрать отчёт: {e}")
    _ready = st.session_state.get("pdf_ready")
    if _ready and _ready[0] == sel:
        st.download_button("Скачать PDF-отчёт", _ready[1], file_name=f"TerraTrace_{sel}.pdf",
                           mime="application/pdf", key="pdf_dl")

# ------------------------------------------------------------------ методика
with tab_info:
    st.markdown("""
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
- Устойчивость рейтинга к весам проверяется на вкладке «Топ-20»: 200 пересчётов со случайными весами (±50%) и удаление каждого фактора по очереди. Это показывает, какие участки в топе при любых разумных весах, но не заменяет калибровку по реальным авариям.
- Классы риска определяются фиксированными порогами на неоткалиброванной шкале: распределение по классам — свойство весов, а не доказательство опасности.
- Не учтены: смещения поверхности (InSAR, Sentinel-1), объём и вязкость утечки, сейсмика.
""")

st.markdown('<div class="tt-footer">TerraTrace · демонстрационная версия · данные: OpenStreetMap, Copernicus (Sentinel-2, DEM GLO-30), '
            'SoilGrids, GLiM, NASA, WOKAM, Obu et al. 2018 · веса модели экспертные, проверка на реальных авариях пока не проводилась</div>',
            unsafe_allow_html=True)