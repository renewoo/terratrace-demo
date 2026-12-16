"""
ml/alberta_ml.py — проверка по совету инженера: «ground truth + простое разбиение train/test + классическое ML».

Почему Альберта: в России нет открытой таблицы разливов с точными координатами (см. ground_truth/README.md).
У регулятора Альберты (AER) есть и трубы с паспортом, и все разливы с 2010 года, привязанные к номеру трубы.
Это реальная «правда» (ground truth), на которой можно честно проверить идею модели P.

Что делает:
  1. Берёт нефтяные трубы AER (паспорт: диаметр, стенка, давление MAOP, год лицензии, материал, покрытие, H2S).
  2. Метка = 1, если на этой трубе с 2010 года был разлив нефти по причине самой трубы (коррозия, дефект и т. п.).
  3. Делит трубы на обучение и проверку ПО ТЕРРИТОРИИ (квадраты ~50 км), чтобы модель не «подсматривала»
     в соседние трубы того же месторождения.
  4. Сравнивает на проверочной части:
       - «как в TerraTrace»: взвешенная сумма возраста (вес 18) и давления (вес 8) из scoring.py;
       - логистическую регрессию (простая формула с весами, их можно прочитать);
       - градиентный бустинг по деревьям (классическое ML, «чёрный ящик» посложнее).
  5. Печатает, какие факторы реально связаны с разливами, и сохраняет результаты в ml/results/.

Запуск (из корня репозитория):
    python ml/aer_extract.py          # один раз: делает truth/aer_oil_lines.csv.gz из Pipelines_SHP.zip
    python ml/alberta_ml.py           # обучение и проверка
Нужно: pip install -r requirements-ml.txt
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ml" / "results"
SINCE_YEAR = 2010            # разливы с этого года (раньше база AER неполная)
NOW_YEAR = 2026
OIL_SPILL = "crude|condens|emulsion|bitumen"
OIL_PIPE = "crude|condens|emulsion|bitumen|effluent"
PIPE_CAUSES = ["Corrosion Internal", "Corrosion External", "Pipe Body Failure",
               "Damage by Others (contact damage)", "Construction Deficiency",
               "Mechanical Joint Failure", "Miscellaneous Joint Failure"]
BLOCK_KM = 50                # размер квадрата для территориального разбиения
SEED = 7


def read_layer(zip_path, stem):
    """Читает слой shapefile прямо из zip (без распаковки)."""
    import zipfile
    with zipfile.ZipFile(zip_path) as z:
        inner = [n for n in z.namelist() if Path(n).stem == stem and n.lower().endswith(".shp")]
    if not inner:
        sys.exit(f"В {zip_path} нет слоя {stem}")
    return gpd.read_file(f"zip://{zip_path}!{inner[0]}")


def num(s):
    return pd.to_numeric(s, errors="coerce")


def load(lines_csv, inc_zip):
    print("Читаю нефтяные трубы AER (из ml/aer_extract.py) ...")
    p = pd.read_csv(lines_csv, dtype=str)
    for c in ["len_km", "lon", "lat", "OUT_DIAMET", "WALL_THICK", "PIPE_MAOP", "H2S_CONT"]:
        p[c] = num(p[c])
    # Берём трубы, которые хотя бы часть периода 2010+ могли работать.
    p["lic_year"] = num(p["LICAPPDATE"].astype(str).str[:4])
    p = p[p["SEG_STATUS"].isin(["Operating", "Discontinued", "Abandoned", "Removed"]) & (p["lic_year"] <= NOW_YEAR)]
    p["key"] = p["LIC_LI_NO"].astype(str).str.strip()
    # Метры в проекции Альберты (10TM), чтобы резать территорию на квадраты
    pts = gpd.GeoSeries(gpd.points_from_xy(p["lon"], p["lat"]), crs=4269).to_crs(3400)
    p["x"], p["y"] = pts.x.values, pts.y.values

    # Одна строка = одна лицензионная линия (линия может быть записана несколькими кусками).
    agg = p.groupby("key").agg(
        len_km=("len_km", "sum"), lic_year=("lic_year", "min"),
        diam_mm=("OUT_DIAMET", "max"), wall_mm=("WALL_THICK", "min"),
        maop_kpa=("PIPE_MAOP", "max"), h2s=("H2S_CONT", "max"),
        material=("PIP_MATERL", "first"), ext_coat=("EXT_COAT", "first"), int_coat=("INT_COAT", "first"),
        substance=("SUBSTANCE1", "first"), status=("SEG_STATUS", "first"), field=("FLD_CTR_NM", "first"),
        x=("x", "first"), y=("y", "first"),
    ).reset_index()
    agg = agg[agg["len_km"] > 0.05]
    print(f"  нефтяных линий: {len(agg)}, длина {agg.len_km.sum():.0f} км")

    print("Читаю разливы AER ...")
    d = read_layer(inc_zip, "Release_Incidents_GCS_NAD83")
    d["year"] = num(d["INCI_DATE"].astype(str).str[:4])
    d["key"] = d["LICENCE_NO"].astype(str).str.strip() + "-" + d["PIPE_NUM"].astype(str).str.strip()
    inc = d[(d["LICENCE_TY"] == "Pipeline Licence") & d["SUB_REL_1"].str.contains(OIL_SPILL, case=False, na=False)
            & (d["year"] >= SINCE_YEAR) & d["FAIL_TYPE"].isin(PIPE_CAUSES)]
    cnt = inc.groupby("key").size()
    agg["spills"] = agg["key"].map(cnt).fillna(0).astype(int)
    agg["label"] = (agg["spills"] > 0).astype(int)
    matched = inc["key"].isin(set(agg["key"])).sum()
    print(f"  разливов по причине трубы с {SINCE_YEAR}: {len(inc)}, из них привязано к нашим линиям: {matched}")
    print(f"  линий с разливом: {agg.label.sum()} из {len(agg)} ({agg.label.mean():.1%})")
    return agg, inc


def features(df):
    f = pd.DataFrame(index=df.index)
    f["age"] = (NOW_YEAR - df["lic_year"]).clip(0, 80)
    f["log_len_km"] = np.log1p(df["len_km"])
    f["diam_mm"] = df["diam_mm"]
    f["wall_mm"] = df["wall_mm"]
    f["d_over_t"] = (df["diam_mm"] / df["wall_mm"]).replace([np.inf, -np.inf], np.nan).clip(upper=200)
    f["maop_mpa"] = df["maop_kpa"] / 1000
    f["h2s"] = df["h2s"].fillna(0)
    for c in ["material", "ext_coat", "int_coat", "substance"]:
        f[c] = df[c].fillna("нет данных").astype(str).str.strip().str.lower()
    return f


def terratrace_like(df):
    """Как в scoring.py: возраст (вес 18) и давление (вес 8), остальные факторы паспорта в AER не известны.
    Риск на линию растёт с длиной, поэтому умножаем на длину (иначе сравнение нечестное)."""
    age_f = np.clip((NOW_YEAR - df["lic_year"]) / 50, 0, 1)
    pres_f = np.clip(df["maop_kpa"] / 1000 / 10, 0, 1).fillna(0.5)
    p = (18 * age_f + 8 * pres_f) / 26
    return p, p * df["len_km"]


def main():
    lines_csv = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "truth" / "aer_oil_lines.csv.gz"
    inc_zip = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "truth" / "FIS_EDD_SHP.zip"
    OUT.mkdir(parents=True, exist_ok=True)
    df, inc = load(lines_csv, inc_zip)
    X = features(df)
    y = df["label"].values
    groups = (df["x"] // (BLOCK_KM * 1000)).astype(int).astype(str) + "_" + (df["y"] // (BLOCK_KM * 1000)).astype(int).astype(str)

    split = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=SEED)
    tr, te = next(split.split(X, y, groups))
    print(f"\nРазбиение по территории: обучение {len(tr)} линий ({y[tr].sum()} с разливом), "
          f"проверка {len(te)} линий ({y[te].sum()} с разливом); квадраты {BLOCK_KM} км не пересекаются")

    num_cols = ["age", "log_len_km", "diam_mm", "wall_mm", "d_over_t", "maop_mpa", "h2s"]
    cat_cols = ["material", "ext_coat", "int_coat", "substance"]
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), cat_cols),
    ])
    models = {
        "Логистическая регрессия": Pipeline([("prep", prep), ("m", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
        "Градиентный бустинг": Pipeline([("prep", ColumnTransformer([
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=False), cat_cols)])),
            ("m", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                 l2_regularization=1.0, random_state=SEED))]),
    }

    def topk_capture(score, yy, share=0.1):
        """Какую долю труб с разливом поймаем, если проверить 10% линий с самым высоким баллом."""
        k = max(1, int(len(score) * share))
        idx = np.argsort(-np.asarray(score))[:k]
        return yy[idx].sum() / max(yy.sum(), 1)

    def topk_capture_km(score, yy, km, share=0.1):
        """То же, но бюджет — 10% километров (честнее для обходов: проверяем километры, а не линии)."""
        order = np.argsort(-np.asarray(score))
        cum = np.cumsum(np.asarray(km)[order])
        idx = order[cum <= share * cum[-1]]
        return yy[idx].sum() / max(yy.sum(), 1)

    rows = []
    yte, km_te = y[te], df["len_km"].values[te]
    tt_p, tt_line = terratrace_like(df.iloc[te])
    base = {"Случайный выбор": np.random.default_rng(SEED).random(len(te)),
            "Только длина линии": df["len_km"].values[te],
            "Как в TerraTrace (возраст+давление), на км": tt_p.values,
            "Как в TerraTrace × длина": tt_line.values}
    for name, s in base.items():
        rows.append((name, s))
    fitted = {}
    for name, m in models.items():
        m.fit(X.iloc[tr], y[tr])
        fitted[name] = m
        rows.append((name, m.predict_proba(X.iloc[te])[:, 1]))

    print("\nРезультат на ПРОВЕРОЧНОЙ территории (модель её не видела):")
    print(f"{'Метод':48s} {'AUC':>6s} {'AP':>6s} {'топ-10% линий':>14s} {'топ-10% км':>11s}")
    res = []
    for name, s in rows:
        auc = roc_auc_score(yte, s)
        ap = average_precision_score(yte, s)
        c1 = topk_capture(s, yte)
        c2 = topk_capture_km(s, yte, km_te)
        print(f"{name:48s} {auc:6.3f} {ap:6.3f} {c1:14.1%} {c2:11.1%}")
        res.append({"method": name, "auc": round(auc, 3), "avg_precision": round(ap, 3),
                    "capture_top10pct_lines": round(c1, 3), "capture_top10pct_km": round(c2, 3)})
    print(f"(доля линий с разливом в проверке: {yte.mean():.1%} — это AP случайного выбора)")

    # Устойчивость: 5 разных территориальных разбиений
    print("\nУстойчивость (5 разных разбиений по территории), AUC:")
    stab = {k: [] for k in ["Как в TerraTrace × длина", "Логистическая регрессия", "Градиентный бустинг"]}
    for i, (tr2, te2) in enumerate(GroupShuffleSplit(n_splits=5, test_size=0.3, random_state=100).split(X, y, groups)):
        stab["Как в TerraTrace × длина"].append(roc_auc_score(y[te2], terratrace_like(df.iloc[te2])[1]))
        for name, m in models.items():
            from sklearn.base import clone
            mm = clone(m).fit(X.iloc[tr2], y[tr2])
            stab[name].append(roc_auc_score(y[te2], mm.predict_proba(X.iloc[te2])[:, 1]))
    for k, v in stab.items():
        print(f"  {k:30s} {np.mean(v):.3f} (от {min(v):.3f} до {max(v):.3f})")

    # Что модель считает важным: коэффициенты логистической регрессии (на стандартизованных признаках)
    lr = fitted["Логистическая регрессия"]
    names = lr.named_steps["prep"].get_feature_names_out()
    coefs = pd.Series(lr.named_steps["m"].coef_[0], index=names).sort_values(key=np.abs, ascending=False)
    print("\nСамые сильные факторы (логистическая регрессия; + повышает риск, − снижает):")
    print(coefs.head(15).round(2).to_string())

    # Частота разливов по возрасту — проверка шкалы age/50 из scoring.py
    df["age"] = NOW_YEAR - df["lic_year"]
    bins = [0, 10, 20, 30, 40, 50, 80]
    by_age = df.groupby(pd.cut(df["age"], bins)).agg(lines=("label", "size"), km=("len_km", "sum"), spills=("spills", "sum"))
    by_age["разливов_на_1000_км"] = (by_age["spills"] / by_age["km"] * 1000).round(1)
    print("\nРазливы (по причине трубы, с 2010) на 1000 км по возрасту трубы:")
    print(by_age.to_string())

    # Какие исходные факторы важны для бустинга: насколько падает AUC, если перемешать один фактор
    from sklearn.inspection import permutation_importance
    gb = fitted["Градиентный бустинг"]
    pi = permutation_importance(gb, X.iloc[te], y[te], scoring="roc_auc", n_repeats=5, random_state=SEED)
    imp = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)
    print("\nВажность факторов для бустинга (на сколько падает AUC без фактора):")
    print(imp.round(3).to_string())

    def rate(col, bins=None):
        g = pd.cut(df[col], bins) if bins is not None else df[col].fillna("нет данных")
        t = df.groupby(g, observed=True).agg(km=("len_km", "sum"), spills=("spills", "sum"))
        t = t[t["km"] >= 300]
        t["разливов_на_1000_км"] = (t["spills"] / t["km"] * 1000).round(1)
        return t.sort_values("разливов_на_1000_км", ascending=False)

    df["maop_mpa"] = df["maop_kpa"] / 1000
    tables = {"material": rate("material"), "int_coat": rate("int_coat"), "substance": rate("substance"),
              "maop_mpa": rate("maop_mpa", [0, 2, 4, 6, 8, 10, 15, 30]), "diam_mm": rate("diam_mm", [0, 70, 100, 130, 200, 400, 2000])}
    for k, t in tables.items():
        print(f"\nРазливы на 1000 км по фактору {k}:")
        print(t.to_string())
        t.to_csv(OUT / f"alberta_spills_by_{k}.csv", encoding="utf-8")
    imp.to_csv(OUT / "alberta_gb_permutation_importance.csv", header=["auc_drop"], encoding="utf-8")
    by_age.to_csv(OUT / "alberta_spills_by_age.csv", encoding="utf-8")
    coefs.to_csv(OUT / "alberta_logreg_coefficients.csv", header=["coef"], encoding="utf-8")
    (OUT / "alberta_results.json").write_text(json.dumps({
        "lines": int(len(df)), "lines_with_spill": int(y.sum()), "spills_matched": int(df["spills"].sum()),
        "since_year": SINCE_YEAR, "split": f"GroupShuffleSplit by {BLOCK_KM} km blocks, test 30%",
        "test_metrics": res, "stability_auc": {k: [round(x, 3) for x in v] for k, v in stab.items()}},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nСохранено в {OUT}")


if __name__ == "__main__":
    main()
