from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr


def add_months(ym: str, delta: int) -> str:
    y, m = int(ym[:4]), int(ym[5:7])
    tot = y * 12 + (m - 1) + delta
    return f"{tot // 12:04d}-{tot % 12 + 1:02d}"


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diffs = pos[:, None] - neg[None, :]
    return float((np.sum(diffs > 0) + 0.5 * np.sum(diffs == 0)) / (len(pos) * len(neg)))


def ols_newey_west(
    y: np.ndarray,
    x_target: np.ndarray,
    controls: np.ndarray,
    max_lag: int = 6,
) -> dict[str, float]:
    n = len(y)
    if n < controls.shape[1] + 5:
        return {
            "partial_r": float("nan"),
            "beta_std": float("nan"),
            "t_nw": float("nan"),
            "r2_base": float("nan"),
            "r2_full": float("nan"),
            "delta_r2": float("nan"),
        }
    x_s = (x_target - x_target.mean()) / max(float(x_target.std()), 1e-8)
    c_s = (controls - controls.mean(axis=0)) / np.maximum(controls.std(axis=0), 1e-8)
    ones = np.ones((n, 1), dtype=np.float64)
    x_base = np.hstack([ones, c_s])
    x_full = np.hstack([ones, x_s[:, None], c_s])

    b_base, *_ = np.linalg.lstsq(x_base, y, rcond=None)
    e_base = y - x_base @ b_base
    b_full, *_ = np.linalg.lstsq(x_full, y, rcond=None)
    e_full = y - x_full @ b_full

    sst = float(np.sum((y - y.mean()) ** 2))
    r2_base = 1.0 - float(np.sum(e_base ** 2)) / max(sst, 1e-12)
    r2_full = 1.0 - float(np.sum(e_full ** 2)) / max(sst, 1e-12)

    bx, *_ = np.linalg.lstsq(x_base, x_s, rcond=None)
    rx = x_s - x_base @ bx
    partial_r = float(pearsonr(rx, e_base).statistic)

    xtx_inv = np.linalg.inv(x_full.T @ x_full)
    xe = x_full * e_full[:, None]
    s_mat = xe.T @ xe
    for lag in range(1, min(max_lag, n - 1) + 1):
        w_l = 1.0 - lag / (max_lag + 1.0)
        g_l = xe[lag:].T @ xe[:-lag]
        s_mat += w_l * (g_l + g_l.T)
    vcov = xtx_inv @ s_mat @ xtx_inv
    se = math.sqrt(max(float(vcov[1, 1]), 1e-18))
    t_nw = float(b_full[1] / se)
    return {
        "partial_r": round(partial_r, 4),
        "beta_std": round(float(b_full[1]), 4),
        "t_nw": round(t_nw, 2),
        "r2_base": round(r2_base, 4),
        "r2_full": round(r2_full, 4),
        "delta_r2": round(r2_full - r2_base, 4),
    }


def load_titles(corpus_index_path: Path | None) -> dict[str, str]:
    if corpus_index_path is None or not corpus_index_path.exists():
        return {}
    out: dict[str, str] = {}
    with corpus_index_path.open(encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            obj = json.loads(ln)
            rp = obj.get("rel_path")
            title = str(obj.get("title") or "").strip()
            if rp and title:
                out[rp] = title
    return out


def compute_fred_horse_race(
    scores: list[dict[str, Any]],
    fred_path: Path,
    *,
    min_year: int = 2000,
) -> dict[str, Any]:
    fred = json.loads(fred_path.read_text(encoding="utf-8"))
    ym_macro: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    q_macro: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    fields = (
        "fed_funds_rate",
        "core_pce_yoy_pct",
        "cpi_yoy_pct",
        "unemployment_rate",
        "treasury_10y_2y_spread",
        "treasury_10y",
    )
    for obj in fred.values():
        d = str(obj.get("date") or "")
        mac = obj.get("macro") or {}
        if len(d) >= 7 and d[:4].isdigit() and d[5:7].isdigit():
            ym = d[:7]
            y_i, m_i = int(d[:4]), int(d[5:7])
            qk = f"{y_i}Q{(m_i - 1) // 3 + 1}"
            for k in fields:
                v = mac.get(k)
                if v is not None:
                    fv = float(v)
                    ym_macro[ym][k].append(fv)
                    q_macro[qk][k].append(fv)

    ym_ffr = {ym: float(np.mean(d["fed_funds_rate"])) for ym, d in ym_macro.items() if d["fed_funds_rate"]}
    ym_pce = {ym: float(np.mean(d["core_pce_yoy_pct"])) for ym, d in ym_macro.items() if d["core_pce_yoy_pct"]}
    ym_cpi = {ym: float(np.mean(d["cpi_yoy_pct"])) for ym, d in ym_macro.items() if d["cpi_yoy_pct"]}
    ym_unemp = {ym: float(np.mean(d["unemployment_rate"])) for ym, d in ym_macro.items() if d["unemployment_rate"]}
    ym_spr = {ym: float(np.mean(d["treasury_10y_2y_spread"])) for ym, d in ym_macro.items() if d["treasury_10y_2y_spread"]}

    model_specs = [
        ("weave_1pass", "Weave-8B (1-pass)"),
        ("weave_22pass", "Weave-8B (2.2-pass)"),
        ("llama70b_v3", "Llama 3.3 70B (61k calls)"),
        ("deepseek_v2", "DeepSeek V3 (71k calls)"),
        ("flash_v2", "Gemini 2.0 Flash (89k calls)"),
    ]

    by_ym: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in scores:
        d = str(r.get("date") or "")
        if len(d) >= 7 and d[:4].isdigit() and int(d[:4]) >= min_year:
            if all(r.get(k) is not None for k, _ in model_specs):
                by_ym[d[:7]].append(r)

    valid_yms = sorted(
        ym
        for ym, lst in by_ym.items()
        if len(lst) >= 2 and ym in ym_ffr and ym in ym_pce and ym in ym_unemp
    )

    out_models: dict[str, Any] = {}
    for key, label in model_specs:
        m_vals = {ym: float(np.mean([float(r[key]) for r in by_ym[ym]])) for ym in valid_yms}

        def corr_horizon(h_months: int) -> dict[str, Any]:
            xs, ys, ctrls = [], [], []
            for ym in valid_yms:
                ym_f = add_months(ym, h_months)
                if ym_f in ym_ffr:
                    xs.append(m_vals[ym])
                    ys.append(ym_ffr[ym_f] - ym_ffr[ym])
                    ctrls.append([ym_ffr[ym], ym_pce[ym], ym_unemp[ym]])
            xa = np.asarray(xs, dtype=np.float64)
            ya = np.asarray(ys, dtype=np.float64)
            ca = np.asarray(ctrls, dtype=np.float64)
            cyc = np.abs(ya) >= 0.25
            auc = roc_auc((ya[cyc] > 0).astype(np.int32), xa[cyc]) if cyc.sum() >= 10 else float("nan")
            nw = ols_newey_west(ya, xa, ca, max_lag=max(3, h_months))
            return {
                "n_months": int(len(xa)),
                "pearson_r": round(float(pearsonr(xa, ya).statistic), 4),
                "spearman_rho": round(float(spearmanr(xa, ya).statistic), 4),
                "hike_vs_cut_auc": round(auc, 4) if not math.isnan(auc) else None,
                "n_cycle_months": int(cyc.sum()),
                "nw_controls": nw,
            }

        xs_all = np.asarray([m_vals[ym] for ym in valid_yms], dtype=np.float64)
        pce_all = np.asarray([ym_pce[ym] for ym in valid_yms], dtype=np.float64)
        cpi_all = np.asarray([ym_cpi.get(ym, np.nan) for ym in valid_yms], dtype=np.float64)
        unemp_all = np.asarray([ym_unemp[ym] for ym in valid_yms], dtype=np.float64)
        spr_all = np.asarray([ym_spr.get(ym, np.nan) for ym in valid_yms], dtype=np.float64)

        m_cpi = ~np.isnan(cpi_all)
        m_spr = ~np.isnan(spr_all)
        out_models[key] = {
            "label": label,
            "fwd_3m_ffr": corr_horizon(3),
            "fwd_6m_ffr": corr_horizon(6),
            "fwd_12m_ffr": corr_horizon(12),
            "contemp_core_pce_r": round(float(pearsonr(xs_all, pce_all).statistic), 4),
            "contemp_cpi_r": round(float(pearsonr(xs_all[m_cpi], cpi_all[m_cpi]).statistic), 4),
            "contemp_unemp_r": round(float(pearsonr(xs_all, unemp_all).statistic), 4),
            "contemp_10y2y_r": round(float(pearsonr(xs_all[m_spr], spr_all[m_spr]).statistic), 4),
        }

    q_series: dict[str, dict[str, float | None]] = {}
    for qk, d in sorted(q_macro.items()):
        q_series[qk] = {
            "fed_funds_rate": round(float(np.mean(d["fed_funds_rate"])), 2) if d["fed_funds_rate"] else None,
            "core_pce_yoy_pct": round(float(np.mean(d["core_pce_yoy_pct"])), 2) if d["core_pce_yoy_pct"] else None,
            "unemployment_rate": round(float(np.mean(d["unemployment_rate"])), 2) if d["unemployment_rate"] else None,
        }

    return {
        "min_year": min_year,
        "n_common_months": len(valid_yms),
        "first_month": valid_yms[0] if valid_yms else None,
        "last_month": valid_yms[-1] if valid_yms else None,
        "models": out_models,
        "quarterly_macro": q_series,
    }


def build_committee_tables(
    scores: list[dict[str, Any]],
    score_key: str,
    titles_map: dict[str, str],
) -> dict[str, Any]:
    yr_means: dict[int, float] = {}
    yr_llama: dict[int, float] = {}
    by_yr: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in scores:
        by_yr[int(r["year"])].append(r)
    for yr, lst in by_yr.items():
        yr_means[yr] = float(np.mean([float(x[score_key]) for x in lst]))
        yr_llama[yr] = float(np.mean([float(x["llama70b_v3"]) for x in lst]))

    def agg_speakers(rows: list[dict[str, Any]], min_n: int) -> list[dict[str, Any]]:
        grp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            grp[str(r["speaker"])].append(r)
        out = []
        for sp, lst in grp.items():
            if len(lst) < min_n:
                continue
            w_raw = [float(x[score_key]) for x in lst]
            l_raw = [float(x["llama70b_v3"]) for x in lst]
            w_adj = [float(x[score_key]) - yr_means[int(x["year"])] for x in lst]
            l_adj = [float(x["llama70b_v3"]) - yr_llama[int(x["year"])] for x in lst]
            yrs = [int(x["year"]) for x in lst]
            out.append(
                {
                    "speaker": sp,
                    "n": len(lst),
                    "first_year": min(yrs),
                    "last_year": max(yrs),
                    "weave_raw": round(float(np.mean(w_raw)), 2),
                    "llama70b_raw": round(float(np.mean(l_raw)), 2),
                    "weave_era_adj": round(float(np.mean(w_adj)), 2),
                    "llama70b_era_adj": round(float(np.mean(l_adj)), 2),
                    "weave_std": round(float(np.std(w_adj)), 2),
                }
            )
        out.sort(key=lambda x: -x["weave_era_adj"])
        return out

    all_speakers = agg_speakers(scores, min_n=15)
    post2020 = agg_speakers([r for r in scores if int(r["year"]) >= 2020], min_n=12)

    by_sp_post: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in scores:
        yr = int(r["year"])
        v = float(r[score_key])
        sp = str(r["speaker"])
        if yr in (2020, 2021):
            by_sp_post[sp]["2020_21"].append(v)
        elif yr in (2022, 2023):
            by_sp_post[sp]["2022_23"].append(v)
        elif yr >= 2024:
            by_sp_post[sp]["2024_26"].append(v)

    pivots = []
    for sp, d in by_sp_post.items():
        if len(d["2020_21"]) >= 3 and len(d["2022_23"]) >= 4:
            m21 = float(np.mean(d["2020_21"]))
            m23 = float(np.mean(d["2022_23"]))
            m25 = float(np.mean(d["2024_26"])) if len(d["2024_26"]) >= 3 else None
            pivots.append(
                {
                    "speaker": sp,
                    "n_20_21": len(d["2020_21"]),
                    "n_22_23": len(d["2022_23"]),
                    "n_24_26": len(d["2024_26"]),
                    "score_20_21": round(m21, 2),
                    "score_22_23": round(m23, 2),
                    "score_24_26": round(m25, 2) if m25 is not None else None,
                    "shift_21_to_23": round(m23 - m21, 2),
                    "shift_23_to_25": round(m25 - m23, 2) if m25 is not None else None,
                }
            )
    pivots.sort(key=lambda x: -x["shift_21_to_23"])

    high_curl_all = sorted(scores, key=lambda x: -float(x["node_curl"]))
    high_curl = []
    for r in high_curl_all[:30]:
        t = str(r.get("title") or titles_map.get(r["id"], "")).strip()
        high_curl.append(
            {
                "id": r["id"],
                "date": r["date"],
                "year": r["year"],
                "speaker": r["speaker"],
                "title": t,
                "weave_score": round(float(r[score_key]), 2),
                "llama70b_v3": round(float(r["llama70b_v3"]), 2),
                "node_curl": round(float(r["node_curl"]), 4),
            }
        )

    return {
        "officials_all_time": all_speakers,
        "officials_post2020": post2020,
        "regime_pivots": pivots,
        "high_curl_speeches": high_curl,
    }


def export_results(
    raw_summary_path: Path,
    raw_scores_path: Path,
    fred_path: Path,
    corpus_index_path: Path | None,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_sum = json.loads(raw_summary_path.read_text(encoding="utf-8"))
    raw_scores = json.loads(raw_scores_path.read_text(encoding="utf-8"))
    titles_map = load_titles(corpus_index_path)

    scores: list[dict[str, Any]] = []
    for r in raw_scores:
        scores.append(
            {
                "id": r["id"],
                "date": r["date"],
                "year": int(r["year"]),
                "speaker": r["speaker"],
                "title": str(r.get("title") or titles_map.get(r["id"], "")).strip(),
                "weave_1pass": r["weave_1pass"],
                "weave_2pass": r["weave_2pass"],
                "weave_22pass": r["weave_22pass"],
                "weave_best": r["weave_best"],
                "llama70b_v3": r["llama70b_v3"],
                "deepseek_v2": r["deepseek_v2"],
                "flash_v2": r["flash_v2"],
                "node_curl": r["node_curl"],
            }
        )

    fred_hr = compute_fred_horse_race(scores, fred_path, min_year=2000)
    committee = build_committee_tables(scores, "weave_best", titles_map)

    q_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in scores:
        d = r["date"]
        if len(d) >= 7 and d[:4].isdigit() and d[5:7].isdigit():
            y_i, m_i = int(d[:4]), int(d[5:7])
            if y_i >= 2000:
                q_buckets[f"{y_i}Q{(m_i - 1) // 3 + 1}"].append(r)

    q_macro = fred_hr["quarterly_macro"]
    quarterly_rows = []
    for qk in sorted(q_buckets):
        lst = q_buckets[qk]
        if len(lst) < 3:
            continue
        ds_vals = [float(x["deepseek_v2"]) for x in lst if x["deepseek_v2"] is not None]
        fl_vals = [float(x["flash_v2"]) for x in lst if x["flash_v2"] is not None]
        mac = q_macro.get(qk, {})
        quarterly_rows.append(
            {
                "quarter": qk,
                "n_speeches": len(lst),
                "weave_best": round(float(np.mean([float(x["weave_best"]) for x in lst])), 3),
                "weave_22pass": round(float(np.mean([float(x["weave_22pass"]) for x in lst])), 3),
                "llama70b_v3": round(float(np.mean([float(x["llama70b_v3"]) for x in lst])), 3),
                "deepseek_v2": round(float(np.mean(ds_vals)), 3) if ds_vals else None,
                "flash_v2": round(float(np.mean(fl_vals)), 3) if fl_vals else None,
                "fed_funds_rate": mac.get("fed_funds_rate"),
                "core_pce_yoy_pct": mac.get("core_pce_yoy_pct"),
                "unemployment_rate": mac.get("unemployment_rate"),
            }
        )

    comp = raw_sum["comparison"]
    clean_runs = {}
    for src_k, dst_k in [
        ("A1_1pass_ruler", "weave_1pass"),
        ("A2_2pass_swiss", "weave_2pass"),
        ("A3_2.2pass_swiss_curl", "weave_22pass"),
    ]:
        if src_k in comp:
            d = dict(comp[src_k])
            d.pop("ckpt_path", None)
            clean_runs[dst_k] = d

    clean_summary = {
        "model": "eltokh7/weave-8b-v0.1",
        "hardware": "1x NVIDIA B200 equiv ($6.25/hr); 4x B200 parallel wall-clock",
        "n_speeches": len(scores),
        "load_sec": raw_sum["load_sec"],
        "cache_hawk_sec": raw_sum["cache_hawk_sec"],
        "cache_dove_sec": raw_sum["cache_dove_sec"],
        "wall_total_sec": raw_sum.get("wall_total_sec"),
        "anchors": raw_sum["anchors"],
        "weave_2pass_vs_22pass_spearman": raw_sum["strategy_a_vs_b_spearman"],
        "runs": clean_runs,
    }

    (out_dir / "summary.json").write_text(json.dumps(clean_summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "fred_horse_race.json").write_text(
        json.dumps({k: v for k, v in fred_hr.items() if k != "quarterly_macro"}, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "committee_analysis.json").write_text(json.dumps(committee, indent=2) + "\n", encoding="utf-8")

    def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_csv(out_dir / "quarterly_index.csv", quarterly_rows)
    write_csv(out_dir / "officials_post2020.csv", committee["officials_post2020"])
    write_csv(out_dir / "officials_all_time.csv", committee["officials_all_time"])
    write_csv(out_dir / "regime_pivots.csv", committee["regime_pivots"])
    write_csv(out_dir / "high_curl_speeches.csv", committee["high_curl_speeches"])

    print(f"Wrote clean results to {out_dir}")
    for k, m in fred_hr["models"].items():
        f3, f6, f12 = m["fwd_3m_ffr"], m["fwd_6m_ffr"], m["fwd_12m_ffr"]
        print(
            f"  {m['label']:28s} | +3m r={f3['pearson_r']:.3f} | "
            f"+6m r={f6['pearson_r']:.3f} AUC={f6['hike_vs_cut_auc']} (NW t={f6['nw_controls']['t_nw']:.2f}, dR2={f6['nw_controls']['delta_r2']:+.4f}) | "
            f"+12m r={f12['pearson_r']:.3f} | PCE r={m['contemp_core_pce_r']:.3f}"
        )


def main() -> None:
    p = argparse.ArgumentParser(description="Compute FRED macro horse race and FOMC committee tables.")
    p.add_argument("--summary", type=Path, required=True)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--fred", type=Path, required=True)
    p.add_argument("--corpus-index", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    args = p.parse_args()
    export_results(args.summary, args.scores, args.fred, args.corpus_index, args.out_dir)


if __name__ == "__main__":
    main()
