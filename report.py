"""
report.py — PDF-отчёт по участку трубопровода (TerraTrace).

Не зависит от Streamlit и геобиблиотек: приложение готовит простые данные (числа, текст, списки координат),
а этот модуль собирает из них страницу A4. Шрифт Liberation Sans (с кириллицей) лежит в assets/fonts.
"""
import datetime
import io
import textwrap
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import mm  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import Flowable, Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle  # noqa: E402

PAGE_W, PAGE_H = A4
MARGIN = 16 * mm
CONTENT_W = PAGE_W - 2 * MARGIN
INK = colors.HexColor("#111311")
GREY = colors.HexColor("#6B7068")
LIME = colors.HexColor("#8DBF10")          # лайм, потемнее: читается на белой бумаге
LINE = colors.HexColor("#D8DCD2")
VERSION = "0.1"

# Подписи отчёта на английском (lang="en"); русский текст остаётся в коде как есть
EN = {
    "1 км": "1 km", "участок": "segment", "путь разлива": "spill path",
    "Вклад в вероятность отказа P, баллы": "Contribution to failure probability P, points",
    "Вклад в тяжесть последствий C, баллы": "Contribution to consequence severity C, points",
    "нет значимых факторов": "no significant factors",
    "низкий": "low", "средний": "medium", "высокий": "high", "критический": "critical",
}


def _t(text, lang):
    return EN.get(text, text) if lang == "en" else text


def _fonts(assets_dir):
    d = Path(assets_dir) / "fonts"
    reg, bold = d / "LiberationSans-Regular.ttf", d / "LiberationSans-Bold.ttf"
    if not (reg.exists() and bold.exists()):
        # Запасной шрифт: DejaVu Sans идёт вместе с matplotlib и тоже содержит кириллицу
        mpl = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        reg, bold = mpl / "DejaVuSans.ttf", mpl / "DejaVuSans-Bold.ttf"
        if not (reg.exists() and bold.exists()):
            raise FileNotFoundError("Не найдены шрифты: ни в assets/fonts, ни в matplotlib.")
    if "LS" not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont("LS", str(reg)))
        pdfmetrics.registerFont(TTFont("LS-B", str(bold)))
        pdfmetrics.registerFontFamily("LS", normal="LS", bold="LS-B", italic="LS", boldItalic="LS-B")


class Banner(Flowable):
    """Чёрная шапка с логотипом, как на сайте."""

    def __init__(self, logo, title, subtitle):
        super().__init__()
        self.logo, self.title, self.subtitle = logo, title, subtitle
        self.width, self.height = CONTENT_W, 26 * mm

    def draw(self):
        c = self.canv
        c.setFillColor(colors.HexColor("#050505"))
        c.roundRect(0, 0, self.width, self.height, 3 * mm, stroke=0, fill=1)
        c.setFillColor(LIME)
        c.rect(0, 0, self.width, 1.2 * mm, stroke=0, fill=1)
        if self.logo and Path(self.logo).exists():
            c.drawImage(str(self.logo), 4 * mm, 3 * mm, width=44 * mm, height=21 * mm, mask="auto",
                        preserveAspectRatio=True, anchor="c")
        c.setFillColor(colors.white)
        c.setFont("LS-B", 15)
        c.drawRightString(self.width - 5 * mm, self.height - 10 * mm, self.title)
        c.setFillColor(colors.HexColor("#BFC4B8"))
        c.setFont("LS", 8.5)
        c.drawRightString(self.width - 5 * mm, self.height - 16 * mm, self.subtitle)


def _lines(ax, segs, color, lw, ls="-", z=2):
    for xy in segs:
        ax.plot(xy[:, 0], xy[:, 1], color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=z)


def _map_png(selected, neighbors, flow, class_colors, seg_id, lang="ru"):
    """Схема участка без подложки: соседние сегменты по классам риска, выбранный выделен, путь разлива пунктиром."""
    fig, ax = plt.subplots(figsize=(7.0, 3.5), dpi=200)
    ax.set_facecolor("#F5F6F2")
    for segs, cls in neighbors:
        _lines(ax, segs, class_colors.get(cls, "#999999"), 2.6, z=2)
    _lines(ax, selected, "#000000", 7.0, z=3)                 # контур под выбранным участком
    _lines(ax, selected, "#E5252A", 4.2, z=4)
    if flow:
        _lines(ax, flow, "#1F78B4", 2.0, ls=(0, (3, 2)), z=5)
    allpts = np.vstack(selected + [p for s, _ in neighbors for p in s] + (flow or []))
    x0, x1, y0, y1 = allpts[:, 0].min(), allpts[:, 0].max(), allpts[:, 1].min(), allpts[:, 1].max()
    padx, pady = (x1 - x0) * 0.08 + 1e-4, (y1 - y0) * 0.12 + 1e-4
    ax.set_xlim(x0 - padx, x1 + padx)
    ax.set_ylim(y0 - pady, y1 + pady)
    lat = float(np.mean([y0, y1]))
    ax.set_aspect(1.0 / np.cos(np.radians(lat)))
    # масштабная линейка 1 км
    km_deg = 1.0 / (111.32 * np.cos(np.radians(lat)))
    bx, by = ax.get_xlim()[0] + padx * 0.6, ax.get_ylim()[0] + pady * 0.5
    ax.plot([bx, bx + km_deg], [by, by], color="#111111", lw=2.2, zorder=6)
    ax.text(bx + km_deg / 2, by + pady * 0.18, _t("1 км", lang), ha="center", va="bottom", fontsize=7, zorder=6)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#C9CEC2")
    handles = [plt.Line2D([0], [0], color="#E5252A", lw=4, label=f"{_t('участок', lang)} {seg_id}")]
    for cls in ("критический", "высокий", "средний", "низкий"):
        handles.append(plt.Line2D([0], [0], color=class_colors[cls], lw=3, label=_t(cls, lang)))
    if flow:
        handles.append(plt.Line2D([0], [0], color="#1F78B4", lw=2, ls=(0, (3, 2)), label=_t("путь разлива", lang)))
    ax.legend(handles=handles, loc="upper right", fontsize=6.5, frameon=True, framealpha=.92, ncol=1)
    buf = io.BytesIO()
    fig.tight_layout(pad=0.4)
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return buf, 7.0 / 3.5


def _bars_png(cp, cc, labels, lang="ru"):
    """Вклад факторов в P и в C (баллы)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), dpi=200)
    for ax, ser, title, col in ((axes[0], cp, "Вклад в вероятность отказа P, баллы", "#5E8F00"),
                                (axes[1], cc, "Вклад в тяжесть последствий C, баллы", "#1F6FA8")):
        s = ser[ser > 0.05].sort_values()
        names = [labels.get(k, k) for k in s.index]
        ax.barh(range(len(s)), s.values, color=col, height=0.62)
        ax.set_yticks(range(len(s)))
        ax.set_yticklabels(["\n".join(textwrap.wrap(n, 26)) for n in names], fontsize=6.3)
        for i, v in enumerate(s.values):
            ax.text(v + 0.3, i, f"{v:.0f}", va="center", fontsize=6.5)
        ax.set_title(_t(title, lang), fontsize=7.5, loc="left", color="#222222")
        ax.tick_params(axis="x", labelsize=6.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if len(s) == 0:
            ax.text(0.5, 0.5, _t("нет значимых факторов", lang), ha="center", va="center", transform=ax.transAxes, fontsize=7)
    fig.tight_layout(pad=0.5)
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return buf, 7.0 / 2.5


def build_report(info, cp, cc, labels, table_rows, selected_lines, neighbor_lines, flow_lines,
                 class_colors, assets_dir, limits, lang="ru"):
    """
    info: словарь {segment_id, region, risk_class, risk, P, C, data_quality, reasons_p, reasons_c, mode_text}
    cp, cc: pandas.Series вкладов факторов (индекс — ключи факторов); labels: ключ -> русское название
    table_rows: список (параметр, значение, источник)
    selected_lines / flow_lines: списки массивов Nx2 (долгота, широта); neighbor_lines: [(список массивов, класс)]
    limits: список строк с ограничениями. Возвращает байты PDF.
    lang: язык подписей отчёта ("ru" по умолчанию или "en"); тексты в info, table_rows и limits
          приложение передаёт уже на нужном языке.
    """
    en = lang == "en"
    assets = Path(assets_dir)
    _fonts(assets)
    st = {
        "body": ParagraphStyle("body", fontName="LS", fontSize=9, leading=12.2, textColor=INK),
        "small": ParagraphStyle("small", fontName="LS", fontSize=7.6, leading=10, textColor=GREY),
        "h2": ParagraphStyle("h2", fontName="LS-B", fontSize=11.5, leading=14, textColor=INK, spaceBefore=7, spaceAfter=3),
        "lab": ParagraphStyle("lab", fontName="LS-B", fontSize=6.8, leading=8.5, textColor=GREY),
        "val": ParagraphStyle("val", fontName="LS-B", fontSize=15, leading=18, textColor=INK),
        "cell": ParagraphStyle("cell", fontName="LS", fontSize=8.4, leading=10.6, textColor=INK),
        "cellb": ParagraphStyle("cellb", fontName="LS-B", fontSize=8.2, leading=10.4, textColor=colors.white),
        "bul": ParagraphStyle("bul", fontName="LS", fontSize=8.8, leading=11.8, textColor=INK, leftIndent=9, bulletIndent=0),
    }
    esc = lambda t: str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")  # noqa: E731
    story = []

    if en:
        story.append(Banner(assets / "logo.png", f"Segment report {info['segment_id']}",
                            f"{info['region']} · generated {datetime.date.today().strftime('%d %b %Y')}"))
    else:
        story.append(Banner(assets / "logo.png", f"Отчёт по участку {info['segment_id']}",
                            f"{info['region']} · сформирован {datetime.date.today().strftime('%d.%m.%Y')}"))
    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph(esc(info["mode_text"]), st["small"]))
    story.append(Spacer(1, 3 * mm))

    # --- сводка
    cls_col = colors.HexColor(class_colors[info["risk_class"]])
    cells = [("RISK CLASS" if en else "КЛАСС РИСКА", _t(info["risk_class"], lang).upper()),
             ("RISK INDEX" if en else "ИНДЕКС РИСКА", f"{info['risk']:.1f}"),
             ("PROBABILITY P" if en else "ВЕРОЯТНОСТЬ P", f"{info['P']:.1f} · P{info['level_p']}" if "level_p" in info else f"{info['P']:.1f}"),
             ("CONSEQUENCE C" if en else "ПОСЛЕДСТВИЯ C", f"{info['C']:.1f} · C{info['level_c']}" if "level_c" in info else f"{info['C']:.1f}"),
             ("DATA COVERAGE" if en else "ПОКРЫТИЕ ДАННЫМИ", f"{info['data_quality']:.0f}%")]
    row = [[Paragraph(a, st["lab"]), Paragraph(esc(b), st["val"] if len(b) < 9 else ParagraphStyle(
        "v2", parent=st["val"], fontSize=11.5, leading=15))] for a, b in cells]
    t = Table([[c[0] for c in row], [c[1] for c in row]], colWidths=[CONTENT_W * w for w in (.26, .17, .19, .19, .19)])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), cls_col), ("BACKGROUND", (1, 0), (-1, -1), colors.HexColor("#F2F4EE")),
        ("BOX", (0, 0), (-1, -1), 0.6, LINE), ("LINEAFTER", (0, 0), (-2, -1), 0.6, colors.white),
        ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, 0), 6), ("BOTTOMPADDING", (0, 1), (-1, 1), 7),
        ("TOPPADDING", (0, 1), (-1, 1), 0), ("BOTTOMPADDING", (0, 0), (-1, 0), 0),
    ]))
    story.append(t)

    # --- схема
    story.append(Paragraph("Segment location" if en else "Положение участка", st["h2"]))
    buf, ratio = _map_png(selected_lines, neighbor_lines, flow_lines, class_colors, info["segment_id"], lang)
    story.append(Image(buf, width=CONTENT_W, height=CONTENT_W / ratio))
    story.append(Paragraph("Sketch without a base map: neighbouring kilometres of the route are coloured by their risk class."
                           if en else
                           "Схема без картографической подложки: соседние километры трассы показаны цветом их класса риска.",
                           st["small"]))

    # --- факторы
    story.append(Paragraph("Why the segment got this score" if en else "Почему участок получил такую оценку", st["h2"]))
    buf2, ratio2 = _bars_png(cp, cc, labels, lang)
    story.append(Image(buf2, width=CONTENT_W, height=CONTENT_W / ratio2))
    for title, key in ((("Failure probability (P)" if en else "Вероятность отказа (P)"), "reasons_p"),
                       (("Consequence severity (C)" if en else "Тяжесть последствий (C)"), "reasons_c")):
        parts = [p.strip() for p in str(info[key]).split(";") if p.strip()]
        story.append(Spacer(1, 1.5 * mm))
        story.append(Paragraph(f"<b>{title}:</b>", st["body"]))
        for p in parts:
            story.append(Paragraph(esc(p), st["bul"], bulletText="•"))

    # --- исходные данные
    heads = ("Parameter", "Value", "Source") if en else ("Параметр", "Значение", "Источник")
    data = [[Paragraph(h, st["cellb"]) for h in heads]]
    data += [[Paragraph(esc(a), st["cell"]), Paragraph(f"<b>{esc(b)}</b>", st["cell"]), Paragraph(esc(c), st["cell"])]
             for a, b, c in table_rows]
    td = Table(data, colWidths=[CONTENT_W * .43, CONTENT_W * .27, CONTENT_W * .30], repeatRows=1)
    td.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#111311")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F6F2")]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(KeepTogether([Paragraph("Input data for the segment" if en else "Исходные данные по участку", st["h2"]), td]))

    # --- ограничения
    lim = [Paragraph("What to keep in mind about this score" if en else "Что важно знать об этой оценке", st["h2"])] + \
          [Paragraph(esc(x), st["bul"], bulletText="•") for x in limits]
    story.append(KeepTogether(lim))

    def footer(canv, doc):
        canv.saveState()
        canv.setStrokeColor(LINE)
        canv.line(MARGIN, 12 * mm, PAGE_W - MARGIN, 12 * mm)
        canv.setFont("LS", 7)
        canv.setFillColor(GREY)
        if en:
            canv.drawString(MARGIN, 8 * mm, f"TerraTrace v{VERSION} · demo version · does not replace an engineering assessment")
            canv.drawRightString(PAGE_W - MARGIN, 8 * mm, f"Page {doc.page}")
        else:
            canv.drawString(MARGIN, 8 * mm, f"TerraTrace v{VERSION} · демонстрационная версия · не заменяет инженерную оценку")
            canv.drawRightString(PAGE_W - MARGIN, 8 * mm, f"Стр. {doc.page}")
        canv.restoreState()

    out = io.BytesIO()
    doc = SimpleDocTemplate(out, pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=12 * mm,
                            bottomMargin=17 * mm,
                            title=(f"TerraTrace — segment report {info['segment_id']}" if en
                                   else f"TerraTrace — отчёт по участку {info['segment_id']}"),
                            author="TerraTrace")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return out.getvalue()
