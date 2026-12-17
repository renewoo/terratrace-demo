"""
sensitivity.py — насколько рейтинг TerraTrace устойчив к выбору весов.

Веса модели экспертные и не откалиброваны. Поэтому важно знать, какие участки попадают в топ
при любых разумных весах, а какие держатся там только благодаря конкретным числам.

Две проверки (обе внутри одной территории, как и рейтинг в приложении):
  1. Случайные веса: каждый вес умножается на случайное число от 0,5 до 1,5 (±50%), расчёт
     повторяется много раз. Для каждого участка считаем, в какой доле сценариев он остаётся в топе.
  2. Удаление одного фактора: вес фактора ставится в 0, остальные пересчитываются.
     Если без фактора участок вылетает из топа, значит его место держится на этом одном факторе.

Модуль без Streamlit, чтобы его можно было тестировать отдельно.
"""
import numpy as np
import pandas as pd

import scoring

ALL_LABELS = {**scoring.P_LABELS, **scoring.C_LABELS}


def pool_size(n_segments):
    """Размер «верхушки» рейтинга: 10% сегментов территории, не меньше 20 и не больше 100.
    Тот же размер, из которого приложение собирает топ-20 (после склейки соседних километров)."""
    return max(20, min(100, int(0.1 * n_segments)))


def perturb(weights, rng, spread=0.5):
    """Каждый вес умножается на случайный множитель из [1 - spread, 1 + spread]."""
    return {k: v * rng.uniform(1 - spread, 1 + spread) for k, v in weights.items()}


def _top_mask(risk, top_n):
    """Булева маска top_n самых рискованных (при равенстве — по порядку строк, детерминированно)."""
    r = np.asarray(risk, dtype=float)
    order = np.argsort(-r, kind="stable")
    mask = np.zeros(len(r), dtype=bool)
    mask[order[:top_n]] = True
    return mask


def _ranks(risk):
    """Место в рейтинге: 1 = самый рискованный (при равенстве — по порядку строк)."""
    r = np.asarray(risk, dtype=float)
    order = np.argsort(-r, kind="stable")
    ranks = np.empty(len(r), dtype=int)
    ranks[order] = np.arange(1, len(r) + 1)
    return ranks


def _spearman(a, b):
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))


def active_factors(FP, FC, w_p, w_c):
    """Факторы, которые реально участвуют в расчёте: вес > 0 и данные есть хотя бы у одного сегмента."""
    keys = [("P", k) for k in FP.columns if w_p.get(k, 0) > 0 and FP[k].notna().any()]
    keys += [("C", k) for k in FC.columns if w_c.get(k, 0) > 0 and FC[k].notna().any()]
    return keys


def monte_carlo(FP, FC, w_p, w_c, top_n, n_runs=200, spread=0.5, seed=0):
    """
    Случайные веса (±spread) n_runs раз.
    Возвращает (per_segment, summary):
      per_segment: DataFrame (индекс как у FP) с колонками
        in_top_share — доля сценариев, где сегмент в top_n;
        rank_base, rank_lo, rank_hi — место при исходных весах и разброс мест (5-й и 95-й перцентили).
      summary: {"spearman_median", "spearman_p5", "overlap_median", "overlap_p5"} — насколько
        рейтинг в целом похож на исходный (overlap — доля исходного top_n, оставшаяся в top_n).
    """
    rng = np.random.default_rng(seed)
    base = scoring.risk_from_factors(FP, FC, w_p, w_c).to_numpy()
    base_top = _top_mask(base, top_n)
    hits = np.zeros(len(base), dtype=int)
    ranks = np.empty((n_runs, len(base)), dtype=int)
    sp, ov = [], []
    for i in range(n_runs):
        r = scoring.risk_from_factors(FP, FC, perturb(w_p, rng, spread), perturb(w_c, rng, spread)).to_numpy()
        top = _top_mask(r, top_n)
        hits += top
        ranks[i] = _ranks(r)
        sp.append(_spearman(base, r))
        ov.append((top & base_top).sum() / max(base_top.sum(), 1))
    per = pd.DataFrame({
        "in_top_share": hits / n_runs,
        "rank_base": _ranks(base),
        "rank_lo": np.percentile(ranks, 5, axis=0).round().astype(int),
        "rank_hi": np.percentile(ranks, 95, axis=0).round().astype(int),
    }, index=FP.index)
    summary = {
        "spearman_median": float(np.median(sp)), "spearman_p5": float(np.percentile(sp, 5)),
        "overlap_median": float(np.median(ov)), "overlap_p5": float(np.percentile(ov, 5)),
    }
    return per, summary


def drop_one(FP, FC, w_p, w_c, top_n, labels=None):
    """
    Убираем по одному фактору (вес = 0).
    Возвращает (by_factor, falls_out):
      by_factor: DataFrame [group, factor, label, kept, top_n] — сколько из исходного top_n осталось в top_n;
      falls_out: DataFrame bool (индекс как у FP, колонки — ключи факторов) — True, если сегмент был
        в top_n и выпал из него без этого фактора.
    """
    labels = labels or ALL_LABELS
    base_top = _top_mask(scoring.risk_from_factors(FP, FC, w_p, w_c), top_n)
    rows, falls = [], {}
    for group, k in active_factors(FP, FC, w_p, w_c):
        wp, wc = dict(w_p), dict(w_c)
        (wp if group == "P" else wc)[k] = 0
        top = _top_mask(scoring.risk_from_factors(FP, FC, wp, wc), top_n)
        rows.append({"group": group, "factor": k, "label": labels.get(k, k),
                     "kept": int((top & base_top).sum()), "top_n": int(base_top.sum())})
        falls[k] = base_top & ~top
    by_factor = pd.DataFrame(rows, columns=["group", "factor", "label", "kept", "top_n"])
    return by_factor, pd.DataFrame(falls, index=FP.index, dtype=bool)


STABILITY_EN = {"устойчиво": "stable", "скорее устойчиво": "mostly stable", "зависит от весов": "weight-dependent"}


def stability_label(share, lang="ru"):
    """Понятная оценка по доле сценариев, в которых участок остаётся в топе."""
    lab = "устойчиво" if share >= 0.9 else "скорее устойчиво" if share >= 0.6 else "зависит от весов"
    return STABILITY_EN[lab] if lang == "en" else lab


def analyze(df, defaults, w_p=None, w_c=None, now_year=None, open_only=False,
            top_n=None, n_runs=200, spread=0.5, seed=0, lang="ru"):
    """
    Полный анализ для одной территории.
    df: сегменты ОДНОЙ территории (как в рейтинге приложения).
    Возвращает dict:
      per_segment: DataFrame (индекс как у df) — in_top_share, rank_base, rank_lo, rank_hi,
                   stability (текст), depends_on (факторы, без которых сегмент выпадает из топа, через запятую);
      summary: общие показатели случайных весов (см. monte_carlo);
      by_factor: сколько участков топа остаётся при удалении каждого фактора;
      top_n, n_runs, spread.
    lang: язык подписей ("ru" по умолчанию или "en"); на расчёт не влияет.
    """
    w_p = w_p or scoring.DEFAULT_W_P
    w_c = w_c or scoring.DEFAULT_W_C
    now_year = now_year or pd.Timestamp.now().year
    top_n = top_n or pool_size(len(df))
    FP, FC, _, _ = scoring.prepare_factors(df, defaults, now_year, open_only)
    per, summary = monte_carlo(FP, FC, w_p, w_c, top_n, n_runs, spread, seed)
    labels = scoring.labels(lang)
    by_factor, falls = drop_one(FP, FC, w_p, w_c, top_n, labels)
    per["stability"] = per["in_top_share"].map(lambda sh: stability_label(sh, lang))
    per["depends_on"] = [", ".join(labels.get(k, k) for k in falls.columns[row]) for row in falls.to_numpy()]
    return {"per_segment": per, "summary": summary, "by_factor": by_factor,
            "top_n": top_n, "n_runs": n_runs, "spread": spread}
