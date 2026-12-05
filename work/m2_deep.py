"""M2: deep models, strict walk-forward (CPU).

  set_attn        80 number-tokens (causal features + learned number embedding),
                  self-attention ACROSS numbers -> one logit per number
  set_attn_stage  the same network fine-tuned on the last 200 draws before each block
                  (the deep form of 阶段性拟合)
  moe             regime-gated mixture of experts: a gate reads the current state and mixes
                  experts that each hold their own number preferences
  seq_gru         GRU over the last 32 draws (hit vector + exit order) -> 80 logits
  seq_tf          temporal transformer over the last 48 draws -> 80 logits

Each block: re-initialise, train on draws < b-100 with early stopping on the last 100
draws before b, then one low-rate pass over those 100, then predict draws b..b+99.
"""
from __future__ import annotations

import argparse
import copy
import time

import numpy as np
import torch
from torch import nn

import kfeat

ap = argparse.ArgumentParser()
ap.add_argument("--synthetic", default="none")
ap.add_argument("--retrain", type=int, default=100)
ap.add_argument("--out", default=r"D:\lootery\work\preds_m2.npz")
args = ap.parse_args()
torch.manual_seed(7)
np.random.seed(7)
torch.set_num_threads(14)

periods, dates, mat, pos, wd = kfeat.load()
T = len(mat)
logw = None
if args.synthetic != "none":
    mat, pos, logw = kfeat.synthetic(args.synthetic, T)
X, names = kfeat.build(mat, pos, wd)
d = X.shape[2]
mu, sd = X[200:800].reshape(-1, d).mean(0), X[200:800].reshape(-1, d).std(0) + 1e-6
Z = torch.tensor((X - mu) / sd, dtype=torch.float32)
Y = torch.tensor(mat, dtype=torch.float32)
seq = torch.tensor(np.concatenate([mat, pos / 20.0], axis=1), dtype=torch.float32)
WIN = {L: seq.unfold(0, L, 1).permute(0, 2, 1).contiguous() for L in (32, 48)}   # WIN[L][t-L] = draws t-L..t-1


class SetAttn(nn.Module):
    def __init__(self, dm=64, layers=2, heads=4, drop=0.2):
        super().__init__()
        self.inp = nn.Linear(d, dm)
        self.emb = nn.Parameter(torch.zeros(80, dm))
        layer = nn.TransformerEncoderLayer(dm, heads, dm * 2, dropout=drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(dm), nn.Linear(dm, 1))

    def forward(self, z):
        return self.out(self.enc(self.inp(z) + self.emb)).squeeze(-1)


class MoE(nn.Module):
    def __init__(self, dm=64, k=4, drop=0.2):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, dm), nn.GELU(), nn.Dropout(drop), nn.Linear(dm, dm), nn.GELU())
        self.heads = nn.Linear(dm, k)
        self.bias = nn.Parameter(torch.zeros(k, 80))
        self.gate = nn.Sequential(nn.Linear(dm, dm), nn.GELU(), nn.Linear(dm, k))

    def forward(self, z):
        h = self.enc(z)
        expert = self.heads(h).permute(0, 2, 1) + self.bias
        w = torch.softmax(self.gate(h.mean(1)), dim=-1)
        return (expert * w.unsqueeze(-1)).sum(1)


class SeqGRU(nn.Module):
    L = 32

    def __init__(self, hid=128, drop=0.2):
        super().__init__()
        self.gru = nn.GRU(160, hid, batch_first=True)
        self.out = nn.Sequential(nn.Dropout(drop), nn.Linear(hid, 80))

    def forward(self, s):
        return self.out(self.gru(s)[0][:, -1])


class SeqTF(nn.Module):
    L = 48

    def __init__(self, dm=96, layers=2, heads=4, drop=0.2):
        super().__init__()
        self.inp = nn.Linear(160, dm)
        self.pe = nn.Parameter(torch.zeros(self.L, dm))
        layer = nn.TransformerEncoderLayer(dm, heads, dm * 2, dropout=drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(dm), nn.Linear(dm, 80))

    def forward(self, s):
        return self.out(self.enc(self.inp(s) + self.pe)[:, -1])


BUILD = {"set_attn": SetAttn, "moe": MoE, "seq_gru": SeqGRU, "seq_tf": SeqTF}
bce = nn.BCEWithLogitsLoss()


def inputs(model, idx):
    L = getattr(model, "L", None)
    return Z[idx] if L is None else WIN[L][idx - L]


def epoch(model, opt, idx):
    model.train()
    perm = idx[torch.randperm(len(idx))]
    for i in range(0, len(perm), 64):
        b = perm[i:i + 64]
        loss = bce(model(inputs(model, b)), Y[b])
        opt.zero_grad()
        loss.backward()
        opt.step()


@torch.no_grad()
def evaluate(model, idx):
    model.eval()
    return float(bce(model(inputs(model, idx)), Y[idx]))


@torch.no_grad()
def predict(model, lo, hi):
    model.eval()
    return model(inputs(model, torch.arange(lo, hi))).numpy()


preds = {n: np.full((T + 1, 80), np.nan, dtype=np.float32) for n in list(BUILD) + ["set_attn_stage"]}
epochs_used = {n: [] for n in BUILD}
t0 = time.time()
for b in range(kfeat.WF_START, T + 1, args.retrain):
    e = min(b + args.retrain, T + 1)
    fit_idx, val_idx = torch.arange(200, b - 100), torch.arange(b - 100, b)
    for name, cls in BUILD.items():
        model = cls()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        best, best_state, bad, used = evaluate(model, val_idx), copy.deepcopy(model.state_dict()), 0, 0
        for ep in range(1, 21):
            epoch(model, opt, fit_idx)
            v = evaluate(model, val_idx)
            if v < best - 1e-5:
                best, best_state, bad, used = v, copy.deepcopy(model.state_dict()), 0, ep
            else:
                bad += 1
                if bad >= 2:
                    break
        model.load_state_dict(best_state)
        epochs_used[name].append(used)
        epoch(model, torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2), val_idx)
        preds[name][b:e] = predict(model, b, e)
        if name == "set_attn":
            ft = copy.deepcopy(model)
            fo = torch.optim.AdamW(ft.parameters(), lr=3e-4, weight_decay=1e-2)
            for _ in range(3):
                epoch(ft, fo, torch.arange(b - 200, b))
            preds["set_attn_stage"][b:e] = predict(ft, b, e)
    print(f"  block {b:>5} ({periods[min(b, T - 1)]}) done, {time.time() - t0:.0f}s", flush=True)

print("  early-stopping epochs kept per block (0 = the untrained network was already the best):")
for n, v in epochs_used.items():
    print(f"    {n:<10} {v}")
np.savez_compressed(args.out, names=np.array(list(preds)), **preds)
idx = np.arange(kfeat.WF_START, T)
if logw is not None:
    print(f"\n  planted-pattern check over {len(idx)} walk-forward draws (null top-5 = 1.25, break-even bar = {kfeat.breakeven_bar(5)[0]:.3f})")
    oracle = np.zeros((T + 1, 80))
    oracle[:T] = logw
    for r in [kfeat.summarize("ORACLE (knows the planted numbers)", oracle, mat, idx)] + [kfeat.summarize(n, p, mat, idx) for n, p in preds.items()]:
        print(f"    {r['name']:<36} top5 {r['hit5']:.4f} z {r['z5']:+6.2f}   top3 {r['hit3']:.4f} z {r['z3']:+6.2f}   选5 ROI {r['roi5']:+7.1%}")
print(f"saved {args.out}  total {time.time() - t0:.0f}s")
