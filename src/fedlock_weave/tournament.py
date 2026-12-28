from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import lsqr
from weave import Weave

CRIT_HAWK = (
    "Speech A expresses a more hawkish monetary policy stance (favoring tighter policy, "
    "higher interest rates, or prioritizing inflation control over growth/employment) than Speech B"
)


def split_into_windows(text: str, n_windows: int = 4) -> list[str]:
    words = text.split()
    n = len(words)
    if n <= 80:
        return [text] * n_windows
    out: list[str] = []
    for w in range(n_windows):
        lo = (w * n) // n_windows
        hi = ((w + 1) * n) // n_windows
        seg = " ".join(words[lo:hi]).strip()
        out.append(seg if seg else text[:400])
    return out


def build_token_rooms(
    indices: list[int],
    item_lens: list[int],
    *,
    header_len: int,
    max_room_tokens: int,
    max_room_items: int,
    min_room_items: int = 8,
) -> list[list[int]]:
    rooms: list[list[int]] = []
    cur: list[int] = []
    cur_tok = header_len
    for g in indices:
        il = int(item_lens[g])
        if cur and (len(cur) >= max_room_items or cur_tok + il > max_room_tokens):
            rooms.append(cur)
            cur = [g]
            cur_tok = header_len + il
        else:
            cur.append(g)
            cur_tok += il
    if cur:
        if rooms and len(cur) < min_room_items:
            rooms[-1].extend(cur)
        else:
            rooms.append(cur)
    return rooms


def batch_rooms_by_length(rooms: list[list[int]], item_lens: list[int], batch_size: int) -> list[list[list[int]]]:
    order = sorted(range(len(rooms)), key=lambda i: sum(item_lens[g] for g in rooms[i]))
    sorted_rooms = [rooms[i] for i in order]
    return [sorted_rooms[s : s + batch_size] for s in range(0, len(sorted_rooms), batch_size)]


def solve_hodge_with_node_curl(
    n_items: int,
    edge_sum_l: dict[tuple[int, int], float],
    edge_sum_w: dict[tuple[int, int], float],
    edge_cnt: dict[tuple[int, int], int],
) -> tuple[np.ndarray, float, np.ndarray]:
    n_edges = len(edge_sum_l)
    rows_idx = np.empty(2 * n_edges, dtype=np.int32)
    cols_idx = np.empty(2 * n_edges, dtype=np.int32)
    vals_arr = np.empty(2 * n_edges, dtype=np.float64)
    rhs = np.empty(n_edges, dtype=np.float64)
    edges_u = np.empty(n_edges, dtype=np.int32)
    edges_v = np.empty(n_edges, dtype=np.int32)
    edge_w = np.empty(n_edges, dtype=np.float64)

    for e_i, ((gi, gj), sl_v) in enumerate(edge_sum_l.items()):
        sw_v = edge_sum_w[(gi, gj)]
        l_mean = sl_v / max(sw_v, 1e-12)
        w_eff = sw_v / max(edge_cnt[(gi, gj)], 1)
        w_sqrt = math.sqrt(max(w_eff, 1e-12))
        rows_idx[2 * e_i] = e_i
        cols_idx[2 * e_i] = gi
        vals_arr[2 * e_i] = w_sqrt
        rows_idx[2 * e_i + 1] = e_i
        cols_idx[2 * e_i + 1] = gj
        vals_arr[2 * e_i + 1] = -w_sqrt
        rhs[e_i] = w_sqrt * l_mean
        edges_u[e_i] = gi
        edges_v[e_i] = gj
        edge_w[e_i] = w_eff

    b_mat = sparse.csr_matrix((vals_arr, (rows_idx, cols_idx)), shape=(n_edges, n_items))
    s = lsqr(b_mat, rhs, atol=1e-7, btol=1e-7)[0].astype(np.float64)
    s -= s.mean()
    resid = b_mat @ s - rhs
    rhs_norm = float(np.linalg.norm(rhs))
    curl_ratio = float(np.linalg.norm(resid) / rhs_norm) if rhs_norm > 1e-8 else 0.0

    node_res_sq = np.zeros(n_items, dtype=np.float64)
    node_w_sum = np.zeros(n_items, dtype=np.float64)
    np.add.at(node_res_sq, edges_u, resid * resid)
    np.add.at(node_res_sq, edges_v, resid * resid)
    np.add.at(node_w_sum, edges_u, edge_w)
    np.add.at(node_w_sum, edges_v, edge_w)
    node_curl = np.sqrt(node_res_sq / np.maximum(node_w_sum, 1e-8))
    return s, curl_ratio, node_curl


def score_corpus(
    texts: list[str],
    *,
    model_id: str = "eltokh7/weave-8b-v0.1",
    criterion: str = CRIT_HAWK,
    n_windows: int = 4,
    max_window_tokens: int = 448,
    max_room_tokens: int = 8500,
    max_room_items: int = 22,
    room_batch_size: int = 4,
    cache_batch_size: int = 64,
    seed: int = 20260715,
) -> dict[str, Any]:
    n_items = len(texts)
    t_load0 = time.perf_counter()
    engine = Weave.from_pretrained(model_id, max_item_tokens=max_window_tokens)
    model = engine.model
    tokenizer = engine.tokenizer
    pool_id = engine.pool_token_id
    load_sec = time.perf_counter() - t_load0

    win_texts: list[str] = []
    item_to_speech: list[int] = []
    win_buckets: list[list[int]] = [[] for _ in range(n_windows)]
    for s_idx, txt in enumerate(texts):
        for w_i, seg in enumerate(split_into_windows(txt, n_windows=n_windows)):
            idx = len(win_texts)
            win_texts.append(seg)
            item_to_speech.append(s_idx)
            win_buckets[w_i].append(idx)

    len_order = sorted(range(len(win_texts)), key=lambda i: len(win_texts[i].split()))
    sorted_texts = [win_texts[i] for i in len_order]

    t_c0 = time.perf_counter()
    with torch.inference_mode():
        cache = model.precompute_lower_item_cache(
            tokenizer,
            mode="order",
            criterion=criterion,
            items=sorted_texts,
            max_item_tokens=max_window_tokens,
            pool_token_id=pool_id,
            batch_size=cache_batch_size,
            offload_cpu=True,
        )
    inv_h: list[Any] = [None] * len(win_texts)
    inv_l: list[int] = [0] * len(win_texts)
    for pos, orig in enumerate(len_order):
        inv_h[orig] = cache["item_h_list"][pos]
        inv_l[orig] = int(cache["item_lens"][pos])
    cache["item_h_list"] = inv_h
    cache["item_lens"] = inv_l
    cache_sec = time.perf_counter() - t_c0

    rng = random.Random(seed)
    rooms: list[list[int]] = []
    for w_i in range(n_windows):
        pool = list(win_buckets[w_i])
        rng.shuffle(pool)
        rooms.extend(
            build_token_rooms(
                pool,
                cache["item_lens"],
                header_len=int(cache["prefix_len"]),
                max_room_tokens=max_room_tokens,
                max_room_items=max_room_items,
            )
        )

    batches = batch_rooms_by_length(rooms, cache["item_lens"], room_batch_size)
    esl: dict[tuple[int, int], float] = defaultdict(float)
    esw: dict[tuple[int, int], float] = defaultdict(float)
    ec: dict[tuple[int, int], int] = defaultdict(int)
    n_pairs = 0

    t_r0 = time.perf_counter()
    with torch.inference_mode():
        for b_rooms in batches:
            out = model.forward_from_lower_cache(cache, blocks_item_indices=b_rooms, loop_steps=1)
            lg_all = out["order_logits"].float().cpu().numpy()
            cp_all = out["order_comparable_probs"].float().cpu().numpy()
            for r_i, nodes in enumerate(b_rooms):
                m = len(nodes)
                n_pairs += m * (m - 1) // 2
                lg, cp = lg_all[r_i], cp_all[r_i]
                for li in range(m):
                    gi = item_to_speech[nodes[li]]
                    for lj in range(li + 1, m):
                        gj = item_to_speech[nodes[lj]]
                        if gi == gj:
                            continue
                        w_e = max(0.03, float(cp[li, lj]) ** 2)
                        v_raw = float(lg[li, lj])
                        key_e, val_e = ((gi, gj), v_raw) if gi < gj else ((gj, gi), -v_raw)
                        esl[key_e] += w_e * val_e
                        esw[key_e] += w_e
                        ec[key_e] += 1
    rooms_sec = time.perf_counter() - t_r0
    s_vec, curl_ratio, node_curl = solve_hodge_with_node_curl(n_items, esl, esw, ec)

    return {
        "scores_raw": s_vec,
        "node_curl": node_curl,
        "curl_ratio": curl_ratio,
        "load_sec": load_sec,
        "cache_sec": cache_sec,
        "inf_sec": cache_sec + rooms_sec,
        "n_rooms": len(rooms),
        "n_pairs": n_pairs,
        "n_unique_pairs": len(esl),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Score an FOMC speech JSONL corpus with Weave-8B.")
    p.add_argument("speeches_jsonl", type=Path, help="JSONL with fields: id, date, speaker, title, text")
    p.add_argument("-o", "--out", type=Path, default=Path("results/scores.json"))
    p.add_argument("--model", default="eltokh7/weave-8b-v0.1")
    p.add_argument("--windows", type=int, default=4)
    p.add_argument("--room-batch-size", type=int, default=4)
    args = p.parse_args()

    rows = [json.loads(ln) for ln in args.speeches_jsonl.open(encoding="utf-8") if ln.strip()]
    texts = [str(r["text"]).strip() for r in rows]
    res = score_corpus(texts, model_id=args.model, n_windows=args.windows, room_batch_size=args.room_batch_size)
    s = res["scores_raw"]
    s_norm = 50.0 + (s - s.mean()) / max(float(s.std()), 1e-8) * 10.0
    out_rows = [
        {
            "id": rows[i]["id"],
            "date": rows[i].get("date", ""),
            "year": int(str(rows[i].get("date") or "2000")[:4]),
            "speaker": rows[i].get("speaker", "Unknown"),
            "title": rows[i].get("title", ""),
            "weave_score": round(float(s_norm[i]), 3),
            "node_curl": round(float(res["node_curl"][i]), 4),
        }
        for i in range(len(rows))
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_rows, indent=2) + "\n", encoding="utf-8")
    print(
        f"Scored {len(rows):,} speeches in {res['inf_sec']/60:.2f}m "
        f"({res['n_rooms']} rooms, {res['n_pairs']:,} pairs) -> {args.out}"
    )


if __name__ == "__main__":
    main()
