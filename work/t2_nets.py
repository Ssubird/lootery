"""T2: neural base learners, walk-forward (CPU), listwise objective.

  setattn   80 number-tokens (69 causal features + learned number embedding), self-attention
            ACROSS numbers; several seeds; plus a stage fine-tuned copy (last 200 draws)
  ctxemb    learned 命盘 model: number embedding x embedding of the day's tokens
            (日干 日支 月支 星期 四化星) + an MLP on the features
  seq       per-number sequence model: a dilated 1-D CNN reads each number's own last 64
            draws (hit + exit order), weights shared across numbers

Loss: listwise cross-entropy, -mean over the 20 drawn numbers of log softmax(score).
A model that has learned nothing scores log(80) = 4.3820; the log prints how far below that
each block's validation loss got.  Blocks of 100 draws; early stopping on the 100 draws
before each block.
"""
from __future__ import annotations

import argparse
import copy
import sys
import time

import numpy as np
import torch
from torch import nn

import engine
import kfeat
import kfeat2

ap = argparse.ArgumentParser()
ap.add_argument("--models", default="setattn,ctxemb,seq")
ap.add_argument("--seeds", type=int, default=2)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--out", default=r"D:\lootery\work\preds_t2.npz")
args = ap.parse_args()
sys.stdout.reconfigure(encoding="utf-8")
torch.set_num_threads(args.threads)
t0 = time.time()
BLOCK, L, UNIFORM = 100, 64, float(np.log(80))

D = kfeat2.load()
X, names, groups, tok = kfeat2.build(D)
mat, pos, periods = D["mat"], D["pos"], D["periods"]
T, d = len(mat), X.shape[2]
ref = X[200:800].reshape(-1, d)
Z = torch.tensor((X - ref.mean(0)) / (ref.std(0) + 1e-6), dtype=torch.float32)
TOK = torch.tensor(tok)
Y = torch.tensor(mat, dtype=torch.float32)
hist = torch.tensor(np.stack([mat, pos / 20.0], axis=2), dtype=torch.float32)        # (T, 80, 2)
SEQ = hist.unfold(0, L, 1)                                                           # (T-L+1, 80, 2, L): window i = draws i..i+L-1


class SetAttn(nn.Module):
    def __init__(self, dm=64):
        super().__init__()
        self.inp = nn.Linear(d, dm)
        self.emb = nn.Parameter(torch.zeros(80, dm))
        layer = nn.TransformerEncoderLayer(dm, 4, dm * 2, dropout=0.2, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(dm), nn.Linear(dm, 1))

    def forward(self, idx):
        return self.out(self.enc(self.inp(Z[idx]) + self.emb)).squeeze(-1)


class CtxEmb(nn.Module):
    def __init__(self, k=16):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 1))
        self.num = nn.Parameter(torch.randn(80, k) * 0.05)
        self.ctx = nn.Linear(TOK.shape[1], k, bias=False)

    def forward(self, idx):
        return self.mlp(Z[idx]).squeeze(-1) + self.ctx(TOK[idx]) @ self.num.T


class SeqCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(2, 16, 5, padding=2), nn.GELU(), nn.Conv1d(16, 16, 5, padding=4, dilation=2), nn.GELU())
        self.feat = nn.Linear(d, 16)
        self.out = nn.Sequential(nn.Dropout(0.2), nn.Linear(48, 1))

    def forward(self, idx):
        h = self.conv(SEQ[idx - L].reshape(-1, 2, L))                               # (B*80, 16, L)
        h = torch.cat([h.mean(2), h[:, :, -1]], dim=1).reshape(len(idx), 80, 32)
        return self.out(torch.cat([h, self.feat(Z[idx])], dim=2)).squeeze(-1)


def loss_fn(logits, y):
    return -(torch.log_softmax(logits, dim=1) * y).sum(1).mean() / 20


def epoch(model, opt, idx):
    model.train()
    perm = idx[torch.randperm(len(idx))]
    for i in range(0, len(perm), 64):
        b = perm[i:i + 64]
        loss = loss_fn(model(b), Y[b])
        opt.zero_grad()
        loss.backward()
        opt.step()


@torch.no_grad()
def evaluate(model, idx):
    model.eval()
    return float(loss_fn(model(idx), Y[idx]))


@torch.no_grad()
def predict(model, lo, hi):
    model.eval()
    return model(torch.arange(lo, hi)).numpy()


def train(cls, seed: int, fine_tune: bool = False):
    torch.manual_seed(seed)
    out = np.full((T + 1, 80), np.nan, dtype=np.float32)
    tuned = np.full((T + 1, 80), np.nan, dtype=np.float32) if fine_tune else None
    log = []
    for b, e in engine.blocks(T, BLOCK):
        fit_idx, val_idx = torch.arange(200, b - 100), torch.arange(b - 100, b)
        model = cls()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        best, state, bad, kept = evaluate(model, val_idx), copy.deepcopy(model.state_dict()), 0, 0
        for ep in range(1, 13):
            epoch(model, opt, fit_idx)
            v = evaluate(model, val_idx)
            if v < best - 1e-5:
                best, state, bad, kept = v, copy.deepcopy(model.state_dict()), 0, ep
            else:
                bad += 1
                if bad >= 2:
                    break
        model.load_state_dict(state)
        train_loss = evaluate(model, fit_idx)
        epoch(model, torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2), val_idx)
        out[b:e] = predict(model, b, e)
        test_loss = evaluate(model, torch.arange(b, min(e, T))) if b < T else float("nan")
        log.append((kept, train_loss - UNIFORM, best - UNIFORM, test_loss - UNIFORM))
        if fine_tune:
            ft = copy.deepcopy(model)
            fo = torch.optim.AdamW(ft.parameters(), lr=3e-4, weight_decay=1e-2)
            for _ in range(3):
                epoch(ft, fo, torch.arange(b - 200, b))
            tuned[b:e] = predict(ft, b, e)
    return out, tuned, np.array(log)


H0 = periods.index(kfeat.HOLDOUT_FIRST_PERIOD)
dev = np.arange(engine.WF_START, H0)
preds = {}
print(f"draws {T}, features {d}, tokens {TOK.shape[1]}; uninformative loss log(80) = {UNIFORM:.4f}; development {len(dev)} draws")
print(f"  {'model':<18}{'epochs kept / block':<46}{'train':>9}{'val':>9}{'next 100':>10}   {'dev AUC':>8}{'z':>7}{'top5':>7}   (loss columns: mean over blocks of loss - log 80; negative = learned something)")


def show(name, s, log=None):
    preds[name] = s
    auc, z = kfeat2.auc_z(kfeat2.auc_per_draw(s, mat, dev))
    h5 = kfeat.topk_hits(s, mat, dev, 5).mean()
    if log is None:
        print(f"  {name:<18}{'(fine-tuned on the last 200 draws)':<46}{'':>28}   {auc:>8.4f}{z:>+7.2f}{h5:>7.3f}  [{time.time() - t0:.0f}s]", flush=True)
    else:
        print(f"  {name:<18}{str(log[:, 0].astype(int).tolist()):<46}{log[:, 1].mean():>+9.4f}{log[:, 2].mean():>+9.4f}{np.nanmean(log[:, 3]):>+10.4f}"
              f"   {auc:>8.4f}{z:>+7.2f}{h5:>7.3f}  [{time.time() - t0:.0f}s]", flush=True)


wanted = args.models.split(",")
if "setattn" in wanted:
    for seed in range(args.seeds):
        s, tuned, log = train(SetAttn, seed, fine_tune=(seed == 0))
        show(f"setattn_s{seed}", s, log)
        if tuned is not None:
            show("setattn_stage", tuned)
if "ctxemb" in wanted:
    for seed in range(args.seeds):
        s, _, log = train(CtxEmb, seed)
        show(f"ctxemb_s{seed}", s, log)
if "seq" in wanted:
    s, _, log = train(SeqCNN, 0)
    show("seqcnn_s0", s, log)
np.savez_compressed(args.out, names=np.array(list(preds)), **preds)
print(f"saved {args.out}; total {time.time() - t0:.0f}s")
