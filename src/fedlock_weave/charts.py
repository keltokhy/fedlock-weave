from __future__ import annotations

import argparse
import base64
import csv
import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

INK = "#1A1A16"
BLUE = "#2438C9"
BLUE_BG = "#EEF2FF"
SLATE = "#475569"
GREY = "#5B636E"
MID = "#94A3B8"
RULE = "#DDE1E7"
FAINT = "#F5F7FA"
AMBER = "#B45309"


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def _t(
    x: float,
    y: float,
    s: str,
    size: float = 18,
    w: int = 500,
    fill: str = INK,
    a: str = "start",
    ls: float = 0.0,
) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{w}" '
        f'fill="{fill}" text-anchor="{a}" letter-spacing="{ls}em">{_esc(s)}</text>'
    )


def _line(x1: float, y1: float, x2: float, y2: float, c: str = RULE, w: float = 1.3, dash: str = "") -> str:
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="{w}"{da}/>'


def _polyline(pts: list[tuple[float, float]], c: str, w: float = 2.5, op: float = 1.0) -> str:
    pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    return (
        f'<polyline fill="none" stroke="{c}" stroke-width="{w}" stroke-linejoin="round" '
        f'stroke-linecap="round" opacity="{op}" points="{pstr}"/>'
    )


def _trunc(s: str, n: int) -> str:
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 1].rstrip() + "..."


def _font_css(font_path: Path | None) -> str:
    if font_path and font_path.exists():
        b64 = base64.b64encode(font_path.read_bytes()).decode()
        return (
            f'@font-face{{font-family:IS;font-weight:400 700;'
            f'src:url(data:font/woff2;base64,{b64}) format("woff2")}}'
            f"body{{margin:0;background:#fff}}svg{{display:block;font-family:IS,system-ui,sans-serif;font-variant-numeric:tabular-nums}}"
        )
    return "body{margin:0;background:#fff}svg{display:block;font-family:Inter,Helvetica Neue,Arial,sans-serif;font-variant-numeric:tabular-nums}"


def _render_svg_to_png(svg_body: str, width: int, height: int, out_png: Path, font_path: Path | None) -> None:
    page = (
        f'<!doctype html><meta charset="utf-8"><style>{_font_css(font_path)}</style>'
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}">{svg_body}</svg>'
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    with tempfile.TemporaryDirectory(dir="/tmp") as d:
        hp = Path(d) / "chart.html"
        hp.write_text(page, encoding="utf-8")
        subprocess.run(
            [
                chrome,
                "--headless=new",
                f"--user-data-dir={d}/c",
                "--hide-scrollbars",
                "--force-device-scale-factor=2",
                f"--window-size={width},{height}",
                "--virtual-time-budget=8000",
                f"--screenshot={out_png}",
                hp.as_uri(),
            ],
            check=True,
            capture_output=True,
            timeout=100,
        )


def render_overview_card(
    summary: dict[str, Any],
    fred_hr: dict[str, Any],
    quarterly: list[dict[str, Any]],
    out_png: Path,
    font_path: Path | None = None,
) -> None:
    W, H, M = 1240, 1290, 68
    m_hr = fred_hr["models"]
    c_w = float(summary["est_b200_usd"])
    t_w = float(summary["inf_min"])

    parts: list[str] = [
        _t(M - 2, 92, "FOMC Hawkishness with Weave-8B", 54, 650, INK, ls=-0.032),
        _t(
            M,
            130,
            f"All {summary['n_speeches']:,} full FOMC speeches scored in {t_w:.1f} minutes for ${c_w:.2f} on one GPU, vs. 61k-89k LLM calls & FRED.",
            19.5,
            500,
            GREY,
            ls=-0.005,
        ),
    ]

    l_x, r_x = 122.0, W - M
    t_y1, b_y1 = 216.0, 488.0
    t_y2, b_y2 = 532.0, 646.0

    qtrs = [q for q in quarterly if int(q["quarter"][:4]) >= 2000]
    n_q = len(qtrs)
    q_to_i = {q["quarter"]: i for i, q in enumerate(qtrs)}

    def x_q(idx: float) -> float:
        return l_x + (idx / max(n_q - 1, 1)) * (r_x - l_x)

    all_y = (
        [float(q["weave"]) for q in qtrs]
        + [float(q["llama70b_v3"]) for q in qtrs]
        + [float(q["deepseek_v2"]) for q in qtrs if q["deepseek_v2"] not in (None, "")]
    )
    y_min = math.floor(min(all_y) / 5.0) * 5.0
    y_max = math.ceil(max(all_y) / 5.0) * 5.0

    def y_v1(val: float) -> float:
        return b_y1 - (val - y_min) / max(y_max - y_min, 1.0) * (b_y1 - t_y1)

    bands = [
        ("2004Q2", "2006Q3", "04-06 Hikes"),
        ("2008Q4", "2015Q3", "GFC / ZIRP"),
        ("2020Q1", "2021Q4", "COVID"),
        ("2022Q1", "2023Q3", "22-23 Hikes"),
    ]
    for q_start, q_end, lbl in bands:
        if q_start in q_to_i and q_end in q_to_i:
            x0, x1 = x_q(q_to_i[q_start]), x_q(q_to_i[q_end])
            parts.append(f'<rect x="{x0:.1f}" y="{t_y1:.1f}" width="{x1 - x0:.1f}" height="{b_y1 - t_y1:.1f}" fill="{FAINT}"/>')
            parts.append(f'<rect x="{x0:.1f}" y="{t_y2:.1f}" width="{x1 - x0:.1f}" height="{b_y2 - t_y2:.1f}" fill="{FAINT}"/>')
            parts.append(_t((x0 + x1) / 2.0, t_y1 - 8, lbl, 13.5, 600, GREY, "middle"))

    parts.append(_t(M, 178, "QUARTERLY FOMC HAWKISHNESS (2000-2026)", 16.0, 700, INK, ls=0.04))
    leg_y = 178.0
    parts.append(_line(r_x - 592, leg_y - 5, r_x - 566, leg_y - 5, BLUE, 3.2))
    parts.append(_t(r_x - 558, leg_y, f"Weave-8B (qtr ρ={summary['quarterly_spearman_vs_llama70b']:.3f})", 15.0, 700, BLUE))
    parts.append(_line(r_x - 344, leg_y - 5, r_x - 318, leg_y - 5, INK, 2.2))
    parts.append(_t(r_x - 310, leg_y, "Llama 3.3 70B (61k)", 15.0, 600, INK))
    parts.append(_line(r_x - 144, leg_y - 5, r_x - 118, leg_y - 5, MID, 1.8))
    parts.append(_t(r_x - 110, leg_y, "DeepSeek V3", 15.0, 500, GREY))

    for gv in range(int(y_min), int(y_max) + 1, 5):
        gy = y_v1(float(gv))
        is_50 = gv == 50
        parts.append(_line(l_x, gy, r_x, gy, MID if is_50 else RULE, 1.3 if is_50 else 0.9, "5,4" if is_50 else ""))
        parts.append(_t(l_x - 12, gy + 5, str(gv), 15.0, 600 if is_50 else 500, INK if is_50 else GREY, "end"))
    parts.append(_line(l_x, b_y1, r_x, b_y1, INK, 1.6))

    pts_d: list[tuple[float, float]] = []
    segs_d: list[list[tuple[float, float]]] = []
    for idx, q in enumerate(qtrs):
        if q["deepseek_v2"] not in (None, ""):
            pts_d.append((x_q(idx), y_v1(float(q["deepseek_v2"]))))
        else:
            if len(pts_d) >= 2:
                segs_d.append(pts_d)
            pts_d = []
    if len(pts_d) >= 2:
        segs_d.append(pts_d)
    for seg in segs_d:
        parts.append(_polyline(seg, MID, 1.5, op=0.8))
    parts.append(_polyline([(x_q(idx), y_v1(float(q["llama70b_v3"]))) for idx, q in enumerate(qtrs)], INK, 2.0, op=0.88))
    parts.append(_polyline([(x_q(idx), y_v1(float(q["weave"]))) for idx, q in enumerate(qtrs)], BLUE, 2.8, op=1.0))

    parts.append(_t(l_x, 520, "EFFECTIVE FED FUNDS RATE (%, FRED)", 13.5, 700, SLATE, ls=0.04))

    def y_v2(val: float) -> float:
        return b_y2 - (val / 7.0) * (b_y2 - t_y2)

    for gv in (0, 3, 6):
        gy = y_v2(float(gv))
        parts.append(_line(l_x, gy, r_x, gy, RULE, 0.9))
        parts.append(_t(l_x - 12, gy + 5, f"{gv}%", 14.5, 500, GREY, "end"))
    parts.append(_line(l_x, b_y2, r_x, b_y2, INK, 1.6))

    ffr_pts = [
        (x_q(idx), y_v2(float(q["fed_funds_rate"])))
        for idx, q in enumerate(qtrs)
        if q["fed_funds_rate"] not in (None, "")
    ]
    if len(ffr_pts) >= 2:
        area_pts = [(ffr_pts[0][0], b_y2)] + ffr_pts + [(ffr_pts[-1][0], b_y2)]
        astr = " ".join(f"{x:.1f},{y:.1f}" for x, y in area_pts)
        parts.append(f'<polygon points="{astr}" fill="{SLATE}" opacity="0.13"/>')
        parts.append(_polyline(ffr_pts, SLATE, 2.0, op=0.95))

    for idx, q in enumerate(qtrs):
        if q["quarter"].endswith("Q1") and int(q["quarter"][:4]) % 2 == 0:
            xq = x_q(idx)
            parts.append(_line(xq, b_y2, xq, b_y2 + 6, INK, 1.4))
            parts.append(_t(xq, b_y2 + 24, q["quarter"][:4], 15.0, 600, INK, "middle"))

    parts.append(_line(M, 694, W - M, 694, RULE, 1.4))

    parts.append(
        _t(
            M,
            732,
            f"EXTERNAL GROUND TRUTH · 6-MONTH FORWARD ΔFFR (FRED, {fred_hr['first_month'][:4]}-{fred_hr['last_month'][:4]})",
            16.0,
            700,
            INK,
            ls=0.035,
        )
    )
    parts.append(
        _t(
            M,
            754,
            "Bars show Newey-West t-statistics controlling for current Fed Funds Rate, Core PCE YoY, and Unemployment (lag = 6m).",
            14.5,
            500,
            GREY,
        )
    )

    pred_rows = [
        (f"Weave-8B ({t_w:.1f}m · ${c_w:.2f})", m_hr["weave"], True),
        ("Llama 3.3 70B (61k calls)", m_hr["llama70b_v3"], False),
        ("DeepSeek V3 (71k calls)", m_hr["deepseek_v2"], False),
        ("Gemini 2.0 Flash (89k calls)", m_hr["flash_v2"], False),
    ]
    bar_l, bar_r = 344.0, 775.0
    max_t = 6.6
    y_p0, p_rh = 776.0, 44.0
    for i, (lbl, mdat, is_w) in enumerate(pred_rows):
        ry = y_p0 + i * p_rh
        f6 = mdat["fwd_6m_ffr"]
        t_nw = float(f6["nw_controls"]["t_nw"])
        dr2 = float(f6["nw_controls"]["delta_r2"])
        auc_v = float(f6["hike_vs_cut_auc"])
        if is_w:
            parts.append(f'<rect x="{M}" y="{ry - 3:.1f}" width="{W - 2*M}" height="{p_rh - 6:.1f}" fill="{BLUE_BG}" rx="4"/>')
        parts.append(_t(bar_l - 16, ry + 25, lbl, 18.0, 700 if is_w else 500, BLUE if is_w else INK, "end"))
        bw = max(6.0, (t_nw / max_t) * (bar_r - bar_l))
        bar_c = BLUE if is_w else (INK if "Llama" in lbl else MID)
        parts.append(f'<rect x="{bar_l:.1f}" y="{ry + 7:.1f}" width="{bw:.1f}" height="23" fill="{bar_c}" rx="3"/>')
        parts.append(
            _t(
                bar_l + bw + 14,
                ry + 25,
                f"t = {t_nw:.2f}  ·  AUC {auc_v:.3f}  ·  ΔR² {dr2:+.3f}",
                17.0,
                700 if is_w else 600,
                BLUE if is_w else INK,
            )
        )

    parts.append(_line(M, 972, W - M, 972, RULE, 1.4))

    parts.append(_t(M, 1012, "FULL-CORPUS COST FOR ALL 3,931 SPEECHES (ZERO TRUNCATION · 1× B200 AT $6.25/HR)", 16.0, 700, INK, ls=0.035))
    cost_rows = [
        (f"Weave-8B ({t_w:.1f}m · 146k pairs)", c_w, f"${c_w:.2f} (1×)", True),
        ("Llama 3.3 70B (DeepInfra, 61k)", 22.75, f"$22.75 ({22.75/c_w:.0f}×)", False),
        ("Gemini 2.0 Flash (89k-105k)", 40.00, f"$40.00 ({40.00/c_w:.0f}×)", False),
        ("DeepSeek V3 (71k calls)", 73.00, f"$73.00 ({73.00/c_w:.0f}×)", False),
        ("Llama 3.3 70B (Groq / OR, 61k)", 130.23, f"$130.23 ({130.23/c_w:.0f}×)", False),
    ]
    c_l, c_r = 358.0, 955.0
    max_c = 136.0
    y_c0, c_rh = 1036.0, 39.0
    for i, (lbl, c_usd, c_txt, is_w) in enumerate(cost_rows):
        ry = y_c0 + i * c_rh
        if is_w:
            parts.append(f'<rect x="{M}" y="{ry - 2:.1f}" width="{W - 2*M}" height="{c_rh - 5:.1f}" fill="{BLUE_BG}" rx="4"/>')
        parts.append(_t(c_l - 16, ry + 23, lbl, 17.0, 700 if is_w else 500, BLUE if is_w else INK, "end"))
        bw = max(5.0, (c_usd / max_c) * (c_r - c_l))
        bar_c = BLUE if is_w else (INK if "Groq" in lbl else MID)
        parts.append(f'<rect x="{c_l:.1f}" y="{ry + 6:.1f}" width="{bw:.1f}" height="20" fill="{bar_c}" rx="3"/>')
        parts.append(_t(c_l + bw + 12, ry + 22, c_txt, 16.5, 700 if is_w else 600, BLUE if is_w else INK))

    parts.append(_line(M, 1244, W - M, 1244, INK, 2.2))
    parts.append(
        _t(
            M,
            1272,
            f"FRED sample: 310 common months (2000-2026). Hike/cut AUC covers |ΔFFR +6m| >= 25 bps. Llama 3.3 70B: 60,800 calls (215.2M in / 4.1M out tokens).",
            15.0,
            500,
            GREY,
        )
    )
    _render_svg_to_png("".join(parts), W, H, out_png, font_path)


def render_committee_card(
    summary: dict[str, Any],
    committee: dict[str, Any],
    out_png: Path,
    font_path: Path | None = None,
) -> None:
    W, H, M = 1240, 880, 68

    parts: list[str] = [
        _t(M - 2, 86, "Inside the FOMC: Hawks, Doves & Dual-Mandate Tension", 40, 650, INK, ls=-0.03),
        _t(
            M,
            120,
            "Left: post-2020 era-adjusted official rankings (n >= 12 speeches). Right: 2020-2026 regime pivots and highest-tension speeches.",
            18.0,
            500,
            GREY,
            ls=-0.005,
        ),
    ]

    parts.append(_t(M, 172, "POST-2020 OFFICIALS (VS. YEARLY COMMITTEE MEAN)", 15.0, 700, INK, ls=0.035))

    post20 = committee["officials_post2020"]
    sel_names = [
        "Alberto G Musalem",
        "James Bullard",
        "Michelle W Bowman",
        "Jeffrey R Schmid",
        "Neel Kashkari",
        "Lorie K Logan",
        "Thomas I Barkin",
        "Esther L George",
        "Jerome H Powell",
        "Christopher J Waller",
        "John C Williams",
        "Lael Brainard",
        "Austan D Goolsbee",
        "Lisa D Cook",
        "Charles L Evans",
        "Philip N Jefferson",
    ]
    by_name = {r["speaker"]: r for r in post20}
    rows_l = [by_name[nm] for nm in sel_names if nm in by_name]

    lbl_x = 240.0
    zero_x = 414.0
    half_w = 148.0
    max_abs = 4.6
    y_top, rh = 212.0, 36.0

    parts.append(_t(zero_x - half_w + 4, y_top - 15, "← Dovish", 13.5, 600, SLATE))
    parts.append(_t(zero_x + half_w - 4, y_top - 15, "Hawkish →", 13.5, 600, BLUE, "end"))

    for i in range(len(rows_l)):
        if i % 2 == 0:
            parts.append(f'<rect x="{M}" y="{y_top + i * rh - 2:.1f}" width="520" height="{rh - 2:.1f}" fill="{FAINT}" rx="3"/>')
    parts.append(_line(zero_x, y_top - 10, zero_x, y_top + len(rows_l) * rh - 4, INK, 1.5))

    for i, r in enumerate(rows_l):
        yc = y_top + i * rh + 13
        short_nm = r["speaker"].split()[0][0] + ". " + r["speaker"].split()[-1]
        is_chair = "Powell" in r["speaker"]
        parts.append(_t(lbl_x - 10, yc + 4.5, f"{short_nm} ({r['n']})", 15.5, 700 if is_chair else 600, INK, "end"))

        wx = zero_x + (r["weave_era_adj"] / max_abs) * half_w
        lx = zero_x + (r["llama70b_era_adj"] / max_abs) * half_w
        c_bar = BLUE if r["weave_era_adj"] >= 0 else SLATE
        bx0 = min(zero_x, wx)
        parts.append(f'<rect x="{bx0:.1f}" y="{yc - 5.5:.1f}" width="{max(2.0, abs(wx - zero_x)):.1f}" height="11" fill="{c_bar}" rx="2" opacity="0.88"/>')
        parts.append(f'<circle cx="{lx:.1f}" cy="{yc:.1f}" r="4.2" fill="white" stroke="{INK}" stroke-width="1.9"/>')
        val_txt = f"{r['weave_era_adj']:+.1f}"
        if r["weave_era_adj"] >= 0:
            parts.append(_t(max(wx, lx) + 8, yc + 4.5, val_txt, 13.5, 700, c_bar))
        else:
            parts.append(_t(min(wx, lx) - 8, yc + 4.5, val_txt, 13.5, 700, c_bar, "end"))

    leg_y = y_top + len(rows_l) * rh + 16
    parts.append(f'<rect x="{M}" y="{leg_y - 9:.1f}" width="16" height="9" fill="{BLUE}" rx="2"/>')
    parts.append(_t(M + 22, leg_y, "Weave-8B (4.9m · $0.51)", 14.0, 600, INK))
    parts.append(f'<circle cx="{M + 206:.1f}" cy="{leg_y - 4.5:.1f}" r="4.2" fill="white" stroke="{INK}" stroke-width="1.9"/>')
    parts.append(_t(M + 218, leg_y, f"Llama 3.3 70B (all-speaker ρ={summary['speaker_era_adj_rho']:.3f})", 14.0, 500, GREY))

    rx0 = 632.0
    rw = W - M - rx0
    parts.append(_line(608, 162, 608, 804, RULE, 1.4))

    parts.append(_t(rx0, 172, "REGIME PIVOTS (2020-21 → 2022-23 → 2024-26)", 15.0, 700, INK, ls=0.035))
    piv_names = ["Jerome H Powell", "John C Williams", "Neel Kashkari", "Mary C Daly", "Loretta J Mester", "Michelle W Bowman"]
    piv_map = {p["speaker"]: p for p in committee["regime_pivots"]}
    piv_rows = [piv_map[nm] for nm in piv_names if nm in piv_map]

    px0, px1 = rx0 + 115.0, rx0 + rw - 16.0

    def x_sc(v: float) -> float:
        return px0 + ((v - 38.0) / 28.0) * (px1 - px0)

    parts.append(_line(x_sc(50.0), 196, x_sc(50.0), 196 + len(piv_rows) * 34, MID, 1.1, "4,4"))
    for gv in (40, 50, 60):
        parts.append(_t(x_sc(float(gv)), 194, str(gv), 12.5, 600 if gv == 50 else 500, GREY, "middle"))

    py0 = 208.0
    for i, p in enumerate(piv_rows):
        yc = py0 + i * 34 + 10
        snm = p["speaker"].split()[-1]
        parts.append(_t(px0 - 12, yc + 4.5, snm, 15.0, 600, INK, "end"))
        x21 = x_sc(p["score_20_21"])
        x23 = x_sc(p["score_22_23"])
        parts.append(_line(x21, yc, x23, yc, BLUE, 2.4))
        parts.append(f'<circle cx="{x21:.1f}" cy="{yc:.1f}" r="5.0" fill="{MID}"/>')
        parts.append(f'<circle cx="{x23:.1f}" cy="{yc:.1f}" r="5.5" fill="{BLUE}"/>')
        if p["score_24_26"] is not None:
            x25 = x_sc(p["score_24_26"])
            parts.append(f'<circle cx="{x25:.1f}" cy="{yc:.1f}" r="4.8" fill="white" stroke="{INK}" stroke-width="2.0"/>')
        parts.append(_t(x23 + 9, yc + 4.5, f"{p['shift_21_to_23']:+.1f}", 13.0, 700, BLUE))

    pleg = py0 + len(piv_rows) * 34 + 14
    parts.append(f'<circle cx="{rx0 + 6:.1f}" cy="{pleg - 4:.1f}" r="4.5" fill="{MID}"/>')
    parts.append(_t(rx0 + 16, pleg, "2020-21", 13.5, 500, GREY))
    parts.append(f'<circle cx="{rx0 + 96:.1f}" cy="{pleg - 4:.1f}" r="5.0" fill="{BLUE}"/>')
    parts.append(_t(rx0 + 106, pleg, "2022-23", 13.5, 600, BLUE))
    parts.append(f'<circle cx="{rx0 + 186:.1f}" cy="{pleg - 4:.1f}" r="4.5" fill="white" stroke="{INK}" stroke-width="2.0"/>')
    parts.append(_t(rx0 + 196, pleg, "2024-26", 13.5, 600, INK))

    parts.append(_line(rx0, 444, rx0 + rw, 444, RULE, 1.4))
    parts.append(_t(rx0, 474, "HIGHEST-TENSION SPEECHES (HODGE CURL)", 15.0, 700, INK, ls=0.035))
    parts.append(_t(rx0, 496, "Speeches whose sections pull in conflicting hawk/dove directions:", 14.0, 500, GREY))

    pick_dates = ["2021-07-29", "2010-11-08", "2010-04-07", "2008-11-13"]
    hc_sel = []
    seen = set()
    for dt in pick_dates:
        for sp in committee["high_curl_speeches"]:
            if sp["date"] == dt and sp["id"] not in seen:
                hc_sel.append(sp)
                seen.add(sp["id"])
                break
    for sp in committee["high_curl_speeches"]:
        if len(hc_sel) >= 4:
            break
        if sp["id"] not in seen:
            hc_sel.append(sp)
            seen.add(sp["id"])

    cy = 514.0
    ch = 72.0
    for idx, sp in enumerate(hc_sel[:4]):
        parts.append(f'<rect x="{rx0:.1f}" y="{cy:.1f}" width="{rw:.1f}" height="{ch - 9:.1f}" fill="{FAINT if idx % 2 == 0 else "#FFFFFF"}" stroke="{RULE}" stroke-width="1" rx="5"/>')
        parts.append(_t(rx0 + 12, cy + 21, f"{sp['date']}  ·  {sp['speaker']}", 15.0, 700, INK))
        parts.append(_t(rx0 + rw - 12, cy + 21, f"curl {sp['node_curl']:.2f}", 14.0, 700, AMBER, "end"))
        parts.append(_t(rx0 + 12, cy + 40, _trunc(sp["title"] or sp["id"], 70), 13.5, 500, SLATE))
        parts.append(_t(rx0 + 12, cy + 56, f"Weave: {sp['weave_score']:.1f}  ·  Llama 3.3 70B: {sp['llama70b_v3']:.1f}", 13.0, 600, BLUE))
        cy += ch

    parts.append(_line(M, 822, W - M, 822, INK, 2.2))
    parts.append(
        _t(
            M,
            848,
            "Era adjustment subtracts each year's committee mean. Node curl measures cross-section disagreement for each speech.",
            15.5,
            500,
            GREY,
        )
    )
    _render_svg_to_png("".join(parts), W, H, out_png, font_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Render FedLock-Weave Swiss-editorial PNG charts.")
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--assets-dir", type=Path, default=Path("assets"))
    p.add_argument("--font", type=Path, default=None)
    args = p.parse_args()

    summary = json.loads((args.results_dir / "summary.json").read_text(encoding="utf-8"))
    fred_hr = json.loads((args.results_dir / "fred_horse_race.json").read_text(encoding="utf-8"))
    committee = json.loads((args.results_dir / "committee_analysis.json").read_text(encoding="utf-8"))
    with (args.results_dir / "quarterly_index.csv").open(encoding="utf-8") as f:
        quarterly = list(csv.DictReader(f))

    render_overview_card(summary, fred_hr, quarterly, args.assets_dir / "fedlock-overview.png", args.font)
    render_committee_card(summary, committee, args.assets_dir / "fomc-committee.png", args.font)
    print(f"Rendered charts in {args.assets_dir}")


if __name__ == "__main__":
    main()
