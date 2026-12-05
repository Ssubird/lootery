"""Super-Composite Multi-Paradigm Experiment (KL8 Pick-3, Pick-4, Pick-5 Cover-6, Pick-10 + Home 3+2+1).

Every candidate is strictly causal (row t uses only draws < t) and is fully rebuilt and retrained
from scratch on every simulated fair-draw history (including native Mingpan/Data lines, isotonic
calibration, 66 causal features, Temporal-Set Transformer with Plackett-Luce exit-order + Fixed-20 Set NLL
+ SPO wheel utility + Test-Time Adaptation, True Adams-MacKay BOCPD run-length posterior, Multi-Scale
Closed-Form TTA Ridge with set-likelihood switching, Home 3+2+1 Joint Wheel Synergy, Non-Monotone Pick-10
Combinatorial Optimizer, and Prize-Aligned Super-Composite Meta-Aggregation).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
REPO = WORK.parent / "repo" / "co-data-mingpan-refactor-generation-core"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(WORK / "research_20261201"))
sys.path.insert(0, str(WORK / "research_20261201_home"))

import kfeat  # noqa: E402
from co_data_mingpan.prediction.user_rule import cold_ranking  # noqa: E402
from co_data_mingpan.sources import native, native_bundle  # noqa: E402
from home_experiment import replay_sources, take_roles  # noqa: E402
from set_math import conditional_set_nll, expected_return, numpy_log_partition, payout  # noqa: E402
from super_math import (  # noqa: E402
    bocpd_set_filter,
    causal_pairwise_synergy,
    joint_wheel_321_pick,
    optimize_pick10_ticket,
    plackett_luce_order_nll,
    pos_to_order_tensor,
    torch_soft_payout_loss,
)

CFG = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
START = int(CFG["model_start"])
PLAYS = {k: (int(v[0]), int(v[1])) for k, v in CFG["plays"].items()}
CANDIDATES = list(CFG["candidates"])
UNIFORM_NLL = math.lgamma(81) - math.lgamma(21) - math.lgamma(61)


def subset_nll(score: np.ndarray, y: np.ndarray) -> np.ndarray:
    return numpy_log_partition(score, 20) - (score * y).sum(axis=-1)


def build_super_features(mat: np.ndarray, pos: np.ndarray, wd: np.ndarray, store: dict[str, np.ndarray], F_ord: np.ndarray, R_ord: np.ndarray) -> np.ndarray:
    """Build causal feature tensor X[T+1, 80, d] combining 46 endogenous features (including exit order),
    long-horizon frequencies (365, 730), native calibrated surfaces (Mingpan, Data, Fusion, Residual),
    and inverse ranks."""
    X_base, _ = kfeat.build(mat, pos, wd)
    T = len(mat)
    cs = np.vstack([np.zeros((1, 80), dtype=np.float32), np.cumsum(mat, axis=0, dtype=np.float32)])
    long_feats = []
    for L in (365, 730):
        f = np.full((T + 1, 80), 0.25, dtype=np.float32)
        if T + 1 > L:
            f[L:] = (cs[L:] - cs[:-L]) / float(L)
        long_feats.append(f)

    fr = np.argsort(F_ord, axis=1)
    rr = np.argsort(R_ord, axis=1)
    extra = [
        long_feats[0],
        long_feats[1],
        (1.0 - fr / 79.0).astype(np.float32),
        (1.0 - rr / 79.0).astype(np.float32),
    ]
    for key in ("fusion_raw", "fusion_probability", "fusion_uncertainty", "residual_probability", "mingpan_probability", "data_probability"):
        v = store[key].astype(np.float32)
        if key == "fusion_raw":
            v = v / (np.abs(v).sum(axis=1, keepdims=True) + 1e-6) * 20.0
        extra.append(v)
    X = np.concatenate([X_base, np.stack(extra, axis=2)], axis=2).astype(np.float32)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


class TemporalSetOrderNet(nn.Module):
    """Hybrid Dilated-1D Temporal Sequence CNN + Cross-Ball Set Transformer + Learned Ball Embeddings."""

    def __init__(self, d_in: int, dm: int = 48, n_heads: int = 4, n_layers: int = 2, ffn: int = 96, dropout: float = 0.2):
        super().__init__()
        self.seq_conv = nn.Sequential(
            nn.Conv1d(2, 16, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(16, 16, kernel_size=5, padding=4, dilation=2),
            nn.GELU(),
        )
        self.feat_proj = nn.Linear(d_in + 32, dm)
        self.ball_emb = nn.Parameter(torch.zeros(80, dm))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dm, nhead=n_heads, dim_feedforward=ffn, dropout=dropout, batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(dm), nn.Linear(dm, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x_feat: torch.Tensor, x_seq: torch.Tensor) -> torch.Tensor:
        # x_feat: (B, 80, d_in), x_seq: (B, 80, 2, L)
        B = x_feat.shape[0]
        h_seq = self.seq_conv(x_seq.reshape(B * 80, 2, -1))
        h_pool = torch.cat([h_seq.mean(dim=2), h_seq[:, :, -1]], dim=1).reshape(B, 80, 32)
        h = self.feat_proj(torch.cat([x_feat, h_pool], dim=-1)) + self.ball_emb
        s = self.transformer(h)
        out = self.head(s).squeeze(-1)
        return out - out.mean(dim=-1, keepdim=True)


def fit_temporal_set_spo_net(X: np.ndarray, mat: np.ndarray, pos: np.ndarray, quiet: bool = False) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Walk-forward training with Joint Loss = Fixed-20 Set NLL + Plackett-Luce Exit-Order NLL + SPO Wheel Utility,
    early-stopped by exact validation Set NLL, followed by guarded Test-Time Adaptation (TTA) on recent window."""
    ncfg = CFG["neural"]
    torch.manual_seed(int(ncfg["seed"]))
    T, _, d = X.shape[0] - 1, X.shape[1], X.shape[2]
    L = int(ncfg["seq_window"])

    # Build causal sequence tensor: for draw t >= L, seq_all[t] contains draws t-L .. t-1 (strictly causal!)
    raw_hist = np.stack([mat.astype(np.float32), (pos / 20.0).astype(np.float32)], axis=2)  # (T, 80, 2)
    padded = np.concatenate([np.zeros((L, 80, 2), dtype=np.float32), raw_hist], axis=0)     # (T+L, 80, 2)
    # Window i of unfold(0, L, 1) covers padded[i : i+L] = raw_hist[i-L : i], i.e. strictly prior to draw i!
    SEQ_ALL = torch.tensor(padded, dtype=torch.float32).unfold(0, L, 1)  # (T+1, 80, 2, L)

    Y = torch.tensor(mat, dtype=torch.float32)
    order_idx, valid_ord = pos_to_order_tensor(pos, 20)
    pl_uniform = sum(math.log(80 - m) for m in range(20))

    out = np.zeros((T + 1, 80), dtype=np.float32)
    logs: list[dict[str, Any]] = []
    block = int(ncfg["refit_block"])
    val_w = int(ncfg["val_window"])
    tr_w = int(ncfg["train_window"])

    for b in range(START, T + 1, block):
        end = min(T + 1, b + block)
        split = b - val_w
        lo = max(200, split - tr_w)
        ref = X[lo:split].reshape(-1, d)
        mu, sd = ref.mean(axis=0), ref.std(axis=0) + 1e-5
        Z = torch.tensor(np.clip((X[lo:end] - mu) / sd, -8.0, 8.0), dtype=torch.float32)
        S_blk = SEQ_ALL[lo:end]

        model = TemporalSetOrderNet(
            d_in=d, dm=int(ncfg["d_model"]), n_heads=int(ncfg["n_heads"]),
            n_layers=int(ncfg["n_layers"]), ffn=int(ncfg["ffn_dim"]), dropout=float(ncfg["dropout"])
        )
        opt = torch.optim.AdamW(model.parameters(), lr=float(ncfg["lr"]), weight_decay=float(ncfg["weight_decay"]))
        best_val = UNIFORM_NLL
        best_state = copy.deepcopy(model.state_dict())
        kept_ep = 0
        bad = 0
        n_tr = split - lo

        for ep in range(int(ncfg["max_epochs"])):
            model.train()
            perm = torch.randperm(n_tr)
            for a in range(0, n_tr, 64):
                idx = perm[a:a + 64]
                logits = model(Z[idx], S_blk[idx])
                yb = Y[lo + idx]
                loss_set = conditional_set_nll(logits, yb, 20) / 20.0
                loss_pl = (plackett_luce_order_nll(logits, order_idx[lo + idx], valid_ord[lo + idx]) - pl_uniform) / 20.0
                loss_spo = torch_soft_payout_loss(logits, yb, 20)
                loss = loss_set + float(ncfg["plackett_weight"]) * loss_pl + float(ncfg["spo_weight"]) * loss_spo
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            model.eval()
            with torch.no_grad():
                val_logits = model(Z[split - lo:b - lo], S_blk[split - lo:b - lo])
                v_nll = float(conditional_set_nll(val_logits, Y[split:b], 20))
            if v_nll < best_val - 1e-4:
                best_val = v_nll
                best_state = copy.deepcopy(model.state_dict())
                kept_ep = ep + 1
                bad = 0
            else:
                bad += 1
                if bad >= 2:
                    break

        model.load_state_dict(best_state)
        tta_used = False
        if kept_ep > 0 and int(ncfg["tta_steps"]) > 0:
            # Guarded Test-Time Adaptation on the most recent tta_window draws (split..b), checked on last 30 of val
            tta_model = copy.deepcopy(model)
            tta_lo = max(lo, b - int(ncfg["tta_window"]))
            tta_split = max(tta_lo + 30, b - 30)
            if tta_split < b:
                tta_opt = torch.optim.AdamW(tta_model.parameters(), lr=float(ncfg["tta_lr"]), weight_decay=float(ncfg["weight_decay"]))
                with torch.no_grad():
                    base_check = float(conditional_set_nll(model(Z[tta_split - lo:b - lo], S_blk[tta_split - lo:b - lo]), Y[tta_split:b], 20))
                tta_model.train()
                sub_idx = torch.arange(tta_lo - lo, tta_split - lo)
                for _ in range(int(ncfg["tta_steps"])):
                    logits_t = tta_model(Z[sub_idx], S_blk[sub_idx])
                    yt = Y[tta_lo:tta_split]
                    l_t = conditional_set_nll(logits_t, yt, 20) / 20.0 + float(ncfg["spo_weight"]) * torch_soft_payout_loss(logits_t, yt, 20)
                    tta_opt.zero_grad()
                    l_t.backward()
                    nn.utils.clip_grad_norm_(tta_model.parameters(), 1.0)
                    tta_opt.step()
                tta_model.eval()
                with torch.no_grad():
                    after_check = float(conditional_set_nll(tta_model(Z[tta_split - lo:b - lo], S_blk[tta_split - lo:b - lo]), Y[tta_split:b], 20))
                if after_check < base_check - 1e-5:
                    model = tta_model
                    tta_used = True

        model.eval()
        with torch.no_grad():
            out[b:end] = model(Z[b - lo:end - lo], S_blk[b - lo:end - lo]).numpy()
        logs.append({"begin": b, "end": end, "epochs_kept": kept_ep, "val_nll_delta": best_val - UNIFORM_NLL, "tta_used": tta_used})
        if not quiet and (len(logs) % 6 == 0 or end == T + 1):
            print(f"[SetOrderSPO] blk={len(logs)} row={b} ep={kept_ep} val_delta={best_val - UNIFORM_NLL:+.4f} tta={tta_used}", flush=True)

    return out, logs


def fit_bocpd_ensemble(mat: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Multi-hazard Adams-MacKay BOCPD run-length posterior filter with Fixed-Share hazard mixing."""
    bcfg = CFG["bocpd"]
    T = len(mat)
    hazards = [float(h) for h in bcfg["hazards"]]
    dirs = tuple(float(v) for v in bcfg["directions"])
    streams = []
    diags = []
    for h in hazards:
        s, d = bocpd_set_filter(mat, hazard=h, max_run=int(bcfg["max_run"]), prior_strength=float(bcfg["prior_strength"]), directions=dirs)
        streams.append(s)
        diags.append(d)
    S = np.stack(streams, axis=0)  # (H, T+1, 80)
    if len(hazards) == 1:
        return S[0].astype(np.float32), {"hazards": hazards, "details": diags}
    losses = subset_nll(S[:, :T], mat[None])  # (H, T)
    w = np.full(len(hazards), 1.0 / len(hazards))
    out = np.zeros((T + 1, 80), dtype=np.float64)
    for t in range(T + 1):
        out[t] = w @ S[:, t]
        if t < T:
            ww = w * np.exp(-(losses[:, t] - losses[:, t].min()))
            w = 0.985 * ww / ww.sum() + 0.015 / len(hazards)
    return out.astype(np.float32), {"hazards": hazards, "weights_next": w.tolist(), "details": diags}


def fit_tta_multiscale_ridge(X: np.ndarray, mat: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Closed-form per-draw Test-Time Adaptation Ridge across 5 stage windows x 2 regularizers x both signs,
    aggregated causally via exact fixed-20 set likelihood switching!"""
    rcfg = CFG["tta_ridge"]
    T, _, d = len(mat), X.shape[1], X.shape[2]
    ref = X[200:START].reshape(-1, d)
    Z = np.clip((X - ref.mean(0)) / (ref.std(0) + 1e-5), -8.0, 8.0).astype(np.float64)
    G = np.zeros((T + 1, d, d), dtype=np.float64)
    b_vec = np.zeros((T + 1, d), dtype=np.float64)
    G[1:] = np.cumsum(Z[:T].transpose(0, 2, 1) @ Z[:T], axis=0)
    b_vec[1:] = np.cumsum(np.einsum("tni,tn->ti", Z[:T], mat - 0.25), axis=0)

    rows = np.arange(START, T + 1)
    experts = []
    names = []
    eye = np.eye(d, dtype=np.float64)
    for W in rcfg["windows"]:
        W = int(W)
        A = G[rows] - G[np.maximum(0, rows - W)]
        rhs = b_vec[rows] - b_vec[np.maximum(0, rows - W)]
        for lam in rcfg["lambdas"]:
            lam = float(lam)
            w = np.linalg.solve(A + lam * W * 80.0 * eye, rhs[..., None])[..., 0]
            raw = np.zeros((T + 1, 80), dtype=np.float64)
            s_rows = np.einsum("tnd,td->tn", Z[rows], w)
            # Calibrate logit scale softly so single-draw Ridge spikes cannot blow up set NLL
            s_rows = s_rows - s_rows.mean(axis=-1, keepdims=True)
            scale = np.maximum(s_rows.std(axis=-1, keepdims=True), 0.15)
            s_norm = 0.35 * (s_rows / scale)
            raw[rows] = s_norm
            experts.append(raw)
            names.append(f"tta_ridge_W{W}_lam{lam}_pos")
            experts.append(-raw)
            names.append(f"tta_ridge_W{W}_lam{lam}_neg")

    E_arr = np.stack(experts, axis=0)  # (E, T+1, 80)
    E = len(E_arr)
    losses = np.zeros((E, T), dtype=np.float64)
    losses[:, START:T] = subset_nll(E_arr[:, START:T], mat[None, START:T])
    w = np.full(E, 1.0 / E)
    out = np.zeros((T + 1, 80), dtype=np.float64)
    haz = float(rcfg["switch_hazard"])
    for t in range(START, T + 1):
        out[t] = w @ E_arr[:, t]
        if t < T:
            ww = w * np.exp(-(losses[:, t] - losses[:, t].min()))
            w = (1.0 - haz) * ww / ww.sum() + haz / E
    return out.astype(np.float32), {"names": names, "weights_next": w.tolist()}


def build_home_joint_synergy(
    mat: np.ndarray,
    store: dict[str, np.ndarray],
    F_ord: np.ndarray,
    good: np.ndarray,
    composite_base_logits: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Construct Home 3+2+1 Joint Wheel Synergy score field & exact 6-number wheel tickets!

    1. Reconstructs exact Home `home321` (F3 + Cold80_2 + Residual_1) and `cold365_321` as baselines.
    2. For `home_joint_synergy_composite`, computes causal pairwise co-occurrence J_t every 15 draws,
       and selects the 6-ball (F3 in F[:6], C2 in C_adaptive[:8], R1 in R[:6]) maximizing exact 6-ball
       wheel expected payout + pairwise synergy!
    3. Embeds the Home structural hierarchy + composite logits into a full 80-ball score vector so it
       simultaneously generates coherent Pick-3 (top 3), Pick-4 (top 4), Pick-5 Cover-6 (exact 6-ball wheel!),
       and Pick-10!
    """
    hcfg = CFG["home_synergy"]
    T = len(mat)
    C80 = np.zeros_like(F_ord)
    C365 = np.zeros_like(F_ord)
    R_ord = np.zeros_like(F_ord)
    cs = np.vstack([np.zeros((1, 80)), np.cumsum(mat, axis=0)])
    history: list[tuple[int, ...]] = []

    home321_picks = np.zeros((T + 1, 6), dtype=np.int64)
    cold365_picks = np.zeros((T + 1, 6), dtype=np.int64)

    for t in range(T + 1):
        C80[t] = np.asarray(cold_ranking(history)) - 1
        freq365 = cs[t] - cs[max(0, t - 365)]
        C365[t] = np.lexsort((np.arange(80), freq365))
        raw_dict = {i + 1: float(v) for i, v in enumerate(store["fusion_raw"][t])}
        R_ord[t] = np.asarray(native.ranked_numbers(native.residual_attention_scores(raw_dict))) - 1
        home321_picks[t] = take_roles(F_ord[t], C80[t], R_ord[t])[0]
        cold365_picks[t] = take_roles(F_ord[t], C365[t], R_ord[t])[0]
        if t < T and good[t]:
            history.append(tuple((np.flatnonzero(mat[t]) + 1).tolist()))

    # Online causal switching between Cold-80 (consecutive omission) and Cold-365 (annual deficit)
    pay_h80 = np.asarray(payout(5, np.take_along_axis(mat, home321_picks[:T], axis=1).sum(1), covered=6), dtype=float)
    pay_c365 = np.asarray(payout(5, np.take_along_axis(mat, cold365_picks[:T], axis=1).sum(1), covered=6), dtype=float)
    u_80 = np.minimum(np.log1p(pay_h80 / 12.0), 3.0)
    u_365 = np.minimum(np.log1p(pay_c365 / 12.0), 3.0)
    w_cold = np.array([0.5, 0.5], dtype=np.float64)

    synergy_scores = np.zeros((T + 1, 80), dtype=np.float32)
    synergy_wheel6 = np.zeros((T + 1, 6), dtype=np.int64)
    J_cur = np.zeros((80, 80), dtype=np.float64)

    for t in range(START, T + 1):
        if t == START or (t - START) % 15 == 0:
            J_cur = causal_pairwise_synergy(mat[:t], window=int(hcfg["pairwise_window"]), shrink=float(hcfg["pairwise_shrink"]))
        # Blend cold rank score causally using w_cold[0]*C80 + w_cold[1]*C365
        r80 = np.argsort(C80[t])
        r365 = np.argsort(C365[t])
        c_blend_score = w_cold[0] * (1.0 - r80 / 79.0) + w_cold[1] * (1.0 - r365 / 79.0)
        C_use = np.lexsort((np.arange(80), -np.round(c_blend_score, 10)))

        # Native calibrated probability logit + composite base signal
        f_prob = np.clip(store["fusion_probability"][t], 0.05, 0.95)
        f_logit = np.log(f_prob / (1.0 - f_prob))
        f_logit -= f_logit.mean()
        joint_logit = 0.55 * composite_base_logits[t] + 0.45 * f_logit

        wheel6, _ = joint_wheel_321_pick(
            F_ord[t], C_use, R_ord[t], joint_logit, J=J_cur, synergy_weight=float(hcfg["synergy_weight"])
        )
        synergy_wheel6[t] = wheel6

        # Build coherent 80-ball score vector where the chosen 6 wheel balls occupy the top 6 ranks
        # ordered by joint_logit + internal pairwise synergy so Pick-3/Pick-4 take the strongest subset,
        # and Pick-10 extends smoothly to ranks 7..10!
        s_vec = joint_logit.copy()
        in_wheel = np.zeros(80, dtype=bool)
        in_wheel[wheel6] = True
        sub_J = J_cur[np.ix_(wheel6, wheel6)].sum(axis=1)
        wheel_internal = joint_logit[wheel6] + float(hcfg["synergy_weight"]) * sub_J
        # Shift chosen 6 cleanly above non-chosen while keeping calibrated relative scale (~0.25)
        top_non = float(s_vec[~in_wheel].max())
        min_w = float(wheel_internal.min())
        s_vec[wheel6] = top_non + 0.08 + 0.12 * (wheel_internal - min_w) / (float(np.ptp(wheel_internal)) + 1e-6)
        s_vec -= s_vec.mean()
        synergy_scores[t] = s_vec.astype(np.float32)

        if t < T:
            g = np.array([u_80[t], u_365[t]])
            ww = w_cold * np.exp(0.35 * (g - g.max()))
            w_cold = 0.98 * ww / ww.sum() + 0.02 * 0.5

    return synergy_scores, R_ord, {"home321": home321_picks, "cold365_321": cold365_picks, "synergy321": synergy_wheel6}


def select_tickets_for_play(score: np.ndarray, play: str, tie: np.ndarray, use_nonmonotone_p10: bool = False) -> np.ndarray:
    k, c = PLAYS[play]
    T_len = len(score)
    if play == "pick10" and use_nonmonotone_p10:
        out = np.zeros((T_len, 10), dtype=np.int64)
        # Before START, score is zero -> topk with tie
        out[:START] = np.argsort(-(score[:START] + tie[:START]), axis=-1, kind="stable")[:, :10]
        for t in range(START, T_len):
            out[t], _ = optimize_pick10_ticket(score[t], tie=tie[t], max_swaps=3)
        return out
    return np.argsort(-(score + tie), axis=-1, kind="stable")[:, :c]


def play_payout_series(picks: np.ndarray, mat: np.ndarray, play: str) -> tuple[np.ndarray, np.ndarray]:
    k, c = PLAYS[play]
    T = len(mat)
    hits = np.take_along_axis(mat, picks[:T], axis=-1).sum(axis=-1).astype(int)
    pay = np.asarray(payout(k, hits, covered=c), dtype=np.float64)
    return hits, pay


def fit_super_composite_meta(
    base_scores: list[np.ndarray],
    mat: np.ndarray,
    play: str,
    tie: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Play-specific prize-aligned online convex + sleeping-uniform aggregation over all 4 paradigms
    + uniform baseline, with exact Non-Monotone Pick-10 combinatorial ticket selection when enabled."""
    mcfg = CFG["meta"]
    T = len(mat)
    k, c = PLAYS[play]
    cost = 2.0 * math.comb(c, k)
    B = np.stack([np.zeros_like(base_scores[0])] + base_scores, axis=0)  # (E=5, T+1, 80)
    B[:, :START] = 0.0
    E = len(B)

    arm_returns = np.zeros((E, T), dtype=np.float64)
    for e_idx in range(E):
        p_e = select_tickets_for_play(B[e_idx, :T], play, tie[:T], use_nonmonotone_p10=(play == "pick10" and e_idx > 0))
        _, arm_returns[e_idx] = play_payout_series(p_e, mat, play)

    gains = np.minimum(np.log1p(arm_returns / cost), float(mcfg["reward_cap"]))
    # Also blend proper set log-likelihood gain (stabilizes low-frequency jackpot plays like Pick-5/Pick-10!)
    set_ll_gain = np.zeros((E, T), dtype=np.float64)
    set_ll_gain[:, START:T] = np.clip(UNIFORM_NLL - subset_nll(B[:, START:T], mat[None, START:T]), -2.0, 2.0)
    total_gain = gains + 0.25 * set_ll_gain

    w = np.full(E, 1.0 / E, dtype=np.float64)
    out_score = np.zeros((T + 1, 80), dtype=np.float32)
    eta = float(mcfg["eta"])
    haz = float(mcfg["hazard"])
    for t in range(START, T + 1):
        out_score[t] = (w @ B[:, t]).astype(np.float32)
        if t < T:
            ww = w * np.exp(eta * (total_gain[:, t] - total_gain[:, t].max()))
            w = (1.0 - haz) * ww / ww.sum() + haz / E

    use_nm10 = bool(mcfg["use_nonmonotone_pick10"]) and (play == "pick10")
    picks = select_tickets_for_play(out_score, play, tie, use_nonmonotone_p10=use_nm10)
    return out_score, picks, w.tolist()


def evaluate_picks(picks: np.ndarray, score: np.ndarray, mat: np.ndarray, periods: list[str], idx: np.ndarray, play: str) -> dict[str, Any]:
    k, c = PLAYS[play]
    cost = 2.0 * math.comb(c, k)
    hits_all, pay_all = play_payout_series(picks, mat, play)
    h, pay = hits_all[idx], pay_all[idx]
    if len(h) == 0:
        return {}
    whole = len(h) // 30
    phase = pay[:whole * 30].reshape(whole, 30).sum(axis=1) - 30.0 * cost if whole else np.array([])
    sd = math.sqrt(c * 0.25 * 0.75 * (80 - c) / 79.0)
    ord_pay = np.sort(pay)[::-1]
    rem1 = float((pay.sum() - ord_pay[0]) / (cost * len(h))) if len(ord_pay) >= 1 else 0.0
    rem2 = float((pay.sum() - ord_pay[:2].sum()) / (cost * len(h))) if len(ord_pay) >= 2 else 0.0
    return {
        "n": int(len(h)),
        "mean_hits": float(h.mean()),
        "hit_z": float((h.mean() - c / 4.0) * math.sqrt(len(h)) / sd),
        "rtp": float(pay.sum() / (cost * len(h))),
        "return_without_largest": rem1,
        "return_without_two_largest": rem2,
        "cost": float(cost * len(h)),
        "payout": float(pay.sum()),
        "largest_payout": float(ord_pay[0]),
        "hit_histogram": np.bincount(h, minlength=c + 1).tolist(),
        "complete_phases": int(whole),
        "phase_profit_rate": float((phase > 0).mean()) if whole else None,
        "phase_median_net": float(np.median(phase)) if whole else None,
        "proper_nll_delta": float((subset_nll(score[idx], mat[idx]) - UNIFORM_NLL).mean()),
        "window_first": periods[idx[0]],
        "window_last": periods[idx[-1]],
    }


def run_pipeline(mat: np.ndarray, pos: np.ndarray, wd: np.ndarray, periods: list[str], quiet: bool = False):
    T = len(mat)
    tie = np.random.default_rng(18001).random((T + 1, 80)) * 1e-9
    store, F_ord, good = replay_sources(mat, periods)
    # Preliminary R_ord for feature construction
    R_init = np.zeros_like(F_ord)
    for t in range(T + 1):
        raw_dict = {i + 1: float(v) for i, v in enumerate(store["fusion_raw"][t])}
        R_init[t] = np.asarray(native.ranked_numbers(native.residual_attention_scores(raw_dict))) - 1

    X = build_super_features(mat, pos, wd, store, F_ord, R_init)
    s_net, net_log = fit_temporal_set_spo_net(X, mat, pos, quiet=quiet)
    s_bocpd, bocpd_log = fit_bocpd_ensemble(mat)
    s_ridge, ridge_log = fit_tta_multiscale_ridge(X, mat)

    comp_base = (0.35 * s_net + 0.40 * s_bocpd + 0.25 * s_ridge).astype(np.float32)
    s_home_syn, _, home_ref_picks = build_home_joint_synergy(mat, store, F_ord, good, comp_base)

    base_map = {
        "plackett_set_spo_net": s_net,
        "true_bocpd_runlength": s_bocpd,
        "tta_multiscale_ridge": s_ridge,
        "home_joint_synergy_composite": s_home_syn,
    }
    base_list = [base_map[n] for n in CANDIDATES[:4]]

    scores_by_play: dict[str, dict[str, np.ndarray]] = {}
    picks_by_play: dict[str, dict[str, np.ndarray]] = {}
    meta_weights: dict[str, list[float]] = {}

    for play in PLAYS:
        scores_by_play[play] = {}
        picks_by_play[play] = {}
        for name in CANDIDATES[:4]:
            sc = base_map[name]
            scores_by_play[play][name] = sc
            use_nm = (play == "pick10") and (name in ("home_joint_synergy_composite", "true_bocpd_runlength"))
            picks_by_play[play][name] = select_tickets_for_play(sc, play, tie, use_nonmonotone_p10=use_nm)
        m_sc, m_pk, m_w = fit_super_composite_meta(base_list, mat, play, tie)
        scores_by_play[play]["super_composite_meta"] = m_sc
        picks_by_play[play]["super_composite_meta"] = m_pk
        meta_weights[play] = m_w

    fit_info = {
        "neural": net_log,
        "bocpd": bocpd_log,
        "tta_ridge_weights_next": ridge_log["weights_next"],
        "meta_weights_next": meta_weights,
    }
    return scores_by_play, picks_by_play, home_ref_picks, fit_info, tie


def run(seed: int | None = None, threads: int = 4) -> dict[str, Any]:
    torch.set_num_threads(threads)
    t0 = time.time()
    periods, dates, mat, pos, wd = kfeat.load()
    if periods[-1] != CFG["data_cutoff"]:
        raise ValueError(f"Frozen cutoff mismatch: expected {CFG['data_cutoff']}, got {periods[-1]}")

    if seed is not None:
        rng = np.random.default_rng(seed)
        order = np.argsort(rng.random(mat.shape), axis=1)[:, :20]
        mat = np.zeros_like(mat)
        pos = np.zeros_like(pos)
        np.put_along_axis(mat, order, 1, axis=1)
        np.put_along_axis(pos, order, np.broadcast_to(np.arange(1, 21), (len(mat), 20)), axis=1)

    scores_by_play, picks_by_play, home_ref_picks, fit_info, tie = run_pipeline(mat, pos, wd, periods, quiet=(seed is not None))

    dev = np.array([i for i, p in enumerate(periods) if i >= START and p < "2026001"])
    i26 = np.array([i for i, p in enumerate(periods) if i >= START and p >= "2026001"])
    full = np.array([i for i, _ in enumerate(periods) if i >= START])
    segments = {"development": dev, "2026_exploratory": i26, "recent60_exploratory": i26[-60:], "full_1318": full}

    metrics: dict[str, Any] = {}
    for play in PLAYS:
        metrics[play] = {}
        for name in CANDIDATES:
            metrics[play][name] = {
                seg: evaluate_picks(picks_by_play[play][name], scores_by_play[play][name], mat, periods, idx, play)
                for seg, idx in segments.items()
            }

    # Reference baselines on Pick-5 Cover-6 (exact Home 3+2+1 and Cold365 3+2+1)
    ref_home_metrics = {
        ref_name: {
            seg: evaluate_picks(pk, np.zeros((len(mat) + 1, 80)), mat, periods, idx, "pick5_cover6")
            for seg, idx in segments.items()
        }
        for ref_name, pk in home_ref_picks.items()
    }

    champions = {
        play: max(
            CANDIDATES,
            key=lambda n: (
                metrics[play][n]["development"]["phase_profit_rate"],
                metrics[play][n]["development"]["rtp"],
            ),
        )
        for play in PLAYS
    }

    # Pre-declared family max statistics across all 5 candidates x 4 plays on 2026_exploratory
    fam_hit_z = max(metrics[p][n]["2026_exploratory"]["hit_z"] for p in PLAYS for n in CANDIDATES)
    fam_rtp = max(metrics[p][n]["2026_exploratory"]["rtp"] for p in PLAYS for n in CANDIDATES)
    fam_phase = max(metrics[p][n]["2026_exploratory"]["phase_profit_rate"] for p in PLAYS for n in CANDIDATES)

    sel_hit_z = max(metrics[p][champions[p]]["2026_exploratory"]["hit_z"] for p in PLAYS)
    sel_rtp = max(metrics[p][champions[p]]["2026_exploratory"]["rtp"] for p in PLAYS)
    sel_phase = max(metrics[p][champions[p]]["2026_exploratory"]["phase_profit_rate"] for p in PLAYS)

    result = {
        "seed": seed,
        "protocol_id": CFG["protocol_id"],
        "protocol_sha256": hashlib.sha256((HERE / "protocol.json").read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "data_last": periods[-1],
        "n_draws": int(len(mat)),
        "seconds": time.time() - t0,
        "development_champions": champions,
        "family_max_2026": {"hit_z": fam_hit_z, "rtp": fam_rtp, "phase_profit_rate": fam_phase},
        "champion_max_2026": {"hit_z": sel_hit_z, "rtp": sel_rtp, "phase_profit_rate": sel_phase},
        "metrics": metrics,
        "home_reference_pick5_cover6": ref_home_metrics,
        "fit": fit_info if seed is None else {"bocpd_weights_next": fit_info["bocpd"].get("weights_next")},
    }

    if seed is None:
        payload = {}
        for p in PLAYS:
            for n in CANDIDATES:
                payload[f"score__{p}__{n}"] = scores_by_play[p][n]
                payload[f"picks__{p}__{n}"] = picks_by_play[p][n]
        payload["periods"] = np.array(periods)
        payload["mat"] = mat
        payload["tie"] = tie
        np.savez_compressed(HERE / "super_predictions.npz", **payload)
        (HERE / "real_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({
            "seconds": round(result["seconds"], 2),
            "champions": champions,
            "family_max_2026": result["family_max_2026"],
            "champion_max_2026": result["champion_max_2026"],
        }, ensure_ascii=False, indent=2), flush=True)
    else:
        dest = HERE / "nulls"
        dest.mkdir(exist_ok=True)
        (dest / f"seed_{seed}.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        print(f"null seed={seed} sec={result['seconds']:.1f} fam_z={fam_hit_z:.3f} fam_rtp={fam_rtp:.3f} sel_rtp={sel_rtp:.3f}", flush=True)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--null-seed", type=int)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    run(args.null_seed, args.threads)
