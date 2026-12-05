"""setticket probe 特征层: RollingState(严格只含 t 之前开奖) + 票级特征。

特征族与 stage39 同源(纯历史可得): 滚动频率/gap/上期重叠/120期 pair-lift 共现/
jaccard-to-recent/结构(和值/跨度/奇偶/区段/尾数/连号/边界/极端冷热)。
防泄漏铁律: 必须先 ticket_features(state, ...) 再 state.update(draws[t])。
"""

from __future__ import annotations

import numpy as np

ROLL_WINDOWS = (30, 60, 120, 240)
CO_WINDOW = 120                         # pair 共现窗(stage39 同款 120)
JAC_RECENT, JAC_LONG = 10, 60
GAP_CAP = 500
N_FEATURES = 22


class RollingState:
    """严格只含 t 之前开奖的滚动结构; 必须先取特征再 update(draws[t])。"""

    def __init__(self, n_universe: int):
        self.n = n_universe
        self.freq = {w: np.zeros(n_universe + 1) for w in ROLL_WINDOWS}
        self.last_seen = np.full(n_universe + 1, -1, dtype=np.int64)
        self.pair = np.zeros((n_universe + 1, n_universe + 1))
        self.mask_hist: list[np.ndarray] = []   # 每期 bool(n+1,), 升序
        self.t = 0

    def update(self, draw: np.ndarray) -> None:
        for w in ROLL_WINDOWS:
            self.freq[w][draw] += 1
            if self.t - w >= 0:
                self.freq[w][self.history_draw(self.t - w)] -= 1
        self.pair[np.ix_(draw, draw)] += 1
        if self.t - CO_WINDOW >= 0:
            old = self.history_draw(self.t - CO_WINDOW)
            self.pair[np.ix_(old, old)] -= 1
        self.last_seen[draw] = self.t
        mask = np.zeros(self.n + 1, dtype=bool)
        mask[draw] = True
        self.mask_hist.append(mask)
        self.t += 1

    def history_draw(self, idx: int) -> np.ndarray:
        return np.flatnonzero(self.mask_hist[idx])


def ticket_features(state: RollingState, tickets: np.ndarray, cfg: tuple) -> np.ndarray:
    """(M, pick) 票 → (M, F) 特征; 只读 state(t 之前的历史)。"""
    n_universe, draw_k = cfg
    t, m = state.t, len(tickets)
    gaps = np.where(state.last_seen >= 0, np.minimum(t - state.last_seen, GAP_CAP), GAP_CAP)
    recent = np.array(state.mask_hist[-JAC_RECENT:]) if state.mask_hist else np.zeros((0, state.n + 1), bool)
    longm = np.array(state.mask_hist[-JAC_LONG:]) if state.mask_hist else recent
    exp_pair = CO_WINDOW * (draw_k / n_universe) * ((draw_k - 1) / (n_universe - 1))
    feats = np.empty((m, N_FEATURES), dtype=np.float32)
    for i, tk in enumerate(tickets):
        pc = state.pair[np.ix_(tk, tk)][np.triu_indices(len(tk), k=1)]
        inter_r = recent[:, tk].sum(axis=1) if len(recent) else np.zeros(1)
        inter_l = longm[:, tk].sum(axis=1) if len(longm) else np.zeros(1)
        union_r = draw_k + len(tk) - inter_r
        feats[i] = [
            *(state.freq[w][tk].mean() / w for w in ROLL_WINDOWS),       # 4 滚动频率
            gaps[tk].mean(), gaps[tk].min(), gaps[tk].max(),             # 3 gap
            inter_r[-1] if len(recent) else 0.0,                          # 上期重叠
            pc.mean() / exp_pair, pc.max() / exp_pair,                    # 2 pair-lift
            (inter_r / union_r).max() if len(recent) else 0.0,            # jac max last10
            inter_l.mean() / draw_k if len(longm) else 0.0,               # 重叠率 last60
            tk.sum() / n_universe, float(tk.max() - tk.min()),            # 和值/跨度
            float((tk % 2).sum()),                                        # 奇数个数
            float(len(np.unique((tk - 1) * 3 // n_universe))),            # 3 区段多样性
            float(len(np.unique(tk % 10))),                               # 尾数多样性
            float((np.diff(tk) == 1).sum()),                              # 连号对数
            float(tk.min()), float(tk.max()),                             # 边界号
            state.freq[240][tk].max() / 240, state.freq[240][tk].min() / 240,  # 极端冷热
        ]
    return feats
