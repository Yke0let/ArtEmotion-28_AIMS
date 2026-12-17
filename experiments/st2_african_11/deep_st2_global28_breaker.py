from __future__ import annotations

import concurrent.futures
import contextlib
import copy
import json
import queue
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.optimize as opt
import torch
import torch.nn as nn
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deep_st2_booster as booster
import run_st2_african11 as base_st2

N_SUBSETS = 8
WORLD_REGIONS: dict[str, list[str]] = {
    "North Africa & Middle East": ["Darija", "Arabic", "Turkish"],
    "West Africa": ["Hausa", "Igbo", "Yoruba"],
    "East Africa": ["Swahili", "Kinyarwanda", "Emakhuwa"],
    "South Africa": ["IsiZulu", "IsiXhosa", "Setswana", "IsiNdebele"],
    "South Asia": ["Hindi", "Tamil", "Urdu"],
    "Central Asia": ["Kazakh", "Kyrgyz", "Uzbek"],
    "Southeast Asia": ["Burmese", "Indonesian", "Malay", "Tagalog", "Thai", "Vietnamese"],
    "East Asia & Global": ["Chinese", "Korean", "English", "Japanese", "Russian", "Spanish", "French", "German"],
}
LANG_TO_WREG = {lang: idx for idx, langs in enumerate(WORLD_REGIONS.values()) for lang in langs}
CODABENCH_21_SET = {
    "Arabic", "Tamil", "Setswana", "Kyrgyz", "Hindi", "Hausa", "Igbo", "Burmese", "Thai", "Vietnamese",
    "IsiZulu", "Swahili", "English", "Malay", "Indonesian", "Korean", "Uzbek", "Chinese", "Yoruba", "Turkish", "Tagalog",
}
GLOBAL_GBDT_CFGS = [
    (750, 0.020, 31, 80, 8.0, 0.55), (750, 0.020, 63, 100, 14.0, 0.50), (750, 0.018, 95, 130, 18.0, 0.45),
    (750, 0.028, 31, 85, 8.0, 0.55), (750, 0.025, 63, 110, 14.0, 0.50), (750, 0.022, 95, 140, 12.0, 0.45),
]
GLOBAL28_MODEL_ORDER: list[tuple[str, str]] = [
    *base_st2.MODEL_ORDER[:17],
    ("w8_prior", "F1+: World-8 Hierarchical Empirical-Bayes Prior"),
    ("w8_gp_corr_transfer", "F2+: World-8 GP + Shrinkage Affinity Transfer"),
    ("w8_vis3072_surprise_bridge", "F3+: World-8 3072d Visual-Surprise Bridge"),
    ("w8_pairwise_mean_consensus", "F2+: World-8 Pairwise Log-Odds Consensus"),
    *base_st2.MODEL_ORDER[17:19],
    ("global_deep_ridge_logodds", "F4+: Global-28 Region-Interaction Ridge"),
    ("global_deep_hist_gbdt", "F4+: Global-28 6x Early-Stopped HistGBDT"),
    ("global_deep_extratrees", "F4+: Global-28 Slot-Bagged ET + RF"),
    *base_st2.MODEL_ORDER[19:25],
    ("global_deep_neural_60nets", "F5+: Global-28 Multi-GPU Neural + TTA (60 Nets)"),
    base_st2.MODEL_ORDER[25],
    ("world8_regional_specialists", "F6+: 8-World-Region Hybrid Cultural Specialists"),
    *base_st2.MODEL_ORDER[26:],
    ("global28_champion_super_ensemble", "F7+: Global-28 Hierarchical Calibrated Super-Ensemble"),
]


def upgrade_net_world8(net: nn.Module) -> nn.Module:
    net.r_emb = nn.Embedding(8, net.r_emb.embedding_dim)
    nn.init.normal_(net.r_emb.weight, std=0.05)
    return net


@torch.no_grad()
def impute_world8_embeddings(model: nn.Module, seen_l: np.ndarray, seen_r8: np.ndarray, wreg_ids: np.ndarray) -> None:
    s_idx, u_idx, r_s, r_u = np.flatnonzero(seen_l), np.flatnonzero(~seen_l), np.flatnonzero(seen_r8), np.flatnonzero(~seen_r8)
    for mod in model.modules():
        if isinstance(mod, nn.Embedding):
            w = mod.weight.data
            if mod.num_embeddings == len(wreg_ids) and len(u_idx) > 0 and len(s_idx) > 0:
                gm = w[torch.as_tensor(s_idx, dtype=torch.long, device=w.device)].mean(dim=0)
                for j in u_idx:
                    sib = [i for i in s_idx if wreg_ids[i] == wreg_ids[j]]
                    w[int(j)] = w[torch.as_tensor(sib, dtype=torch.long, device=w.device)].mean(dim=0) if sib else gm
            elif mod.num_embeddings == 8 and len(r_u) > 0 and len(r_s) > 0:
                rm = w[torch.as_tensor(r_s, dtype=torch.long, device=w.device)].mean(dim=0)
                for r in r_u:
                    w[int(r)] = rm


def global28_neural_loss(logits: torch.Tensor, p_true: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    q, ws = torch.sigmoid(logits).clamp(1e-5, 1.0 - 1e-5), weights.sum().clamp_min(1e-8)
    ll = (weights * (-(p_true * torch.log2(q) + (1.0 - p_true) * torch.log2(1.0 - q)))).sum() / ws
    dq, dp = q - (weights * q).sum() / ws, p_true - (weights * p_true).sum() / ws
    r = (weights * dq * dp).sum() / torch.sqrt(((weights * dq * dq).sum() + 1e-8) * ((weights * dp * dp).sum() + 1e-8))
    m, ps = 0.5 * (p_true + q), p_true.clamp(1e-6, 1.0 - 1e-6)
    kl_p = torch.where(p_true > 1e-6, p_true * torch.log2(ps / m), torch.zeros_like(p_true)) + torch.where(
        p_true < 1.0 - 1e-6, (1.0 - p_true) * torch.log2((1.0 - ps) / (1.0 - m)), torch.zeros_like(p_true)
    )
    jsd = (weights * 0.5 * (kl_p + q * torch.log2(q / m) + (1.0 - q) * torch.log2((1.0 - q) / (1.0 - m)))).sum() / ws
    return ll + 0.14 * (1.0 - r) + 0.09 * jsd


class World8CulturalBridge:
    def __init__(self, all_langs: list[str], vis_cache: dict[str, object]):
        self.all_langs, self.L = all_langs, len(all_langs)
        self.lang_to_id = {l: i for i, l in enumerate(all_langs)}
        self.wreg_ids = np.array([LANG_TO_WREG.get(l, 7) for l in all_langs], dtype=np.int64)
        self.is_afr = np.array([l in base_st2.AFRICAN_SET for l in all_langs], dtype=np.float32)
        self.p_to_idx, self.vis_3large, self.color_32d = vis_cache["p_to_idx"], vis_cache["vis_3large"], vis_cache["color_32d"]

    def fit(self, tr_sh5: pd.DataFrame, tr_sh_all: pd.DataFrame, seed: int = 42) -> "World8CulturalBridge":
        L = self.L
        pi_g5, pi_ga = float(tr_sh5["k"].sum() / tr_sh5["n"].sum()), float(tr_sh_all["k"].sum() / tr_sh_all["n"].sum())
        d_lo = base_st2.logit(pi_g5) - base_st2.logit(pi_ga)
        k5, n5 = tr_sh5.groupby("language")["k"].sum(), tr_sh5.groupby("language")["n"].sum()
        sub_low = tr_sh_all[tr_sh_all["n"] < 5]
        kl, nl = sub_low.groupby("language")["k"].sum(), sub_low.groupby("language")["n"].sum()
        ke, ne = np.zeros(L), np.zeros(L)
        for i, l in enumerate(self.all_langs):
            ck5, cn5, ckl, cnl = float(k5.get(l, 0.0)), float(n5.get(l, 0.0)), float(kl.get(l, 0.0)), float(nl.get(l, 0.0))
            p_adj = float(base_st2.sigmoid(base_st2.logit((ckl + 0.5) / (cnl + 1.0)) + d_lo)) if cnl > 0 else pi_g5
            ke[i], ne[i] = ck5 + 0.65 * cnl * p_adj, cn5 + 0.65 * cnl
        reg_pi = np.array([(ke[self.wreg_ids == r].sum() + 30.0 * pi_g5) / (ne[self.wreg_ids == r].sum() + 30.0) for r in range(8)])
        self.pi8 = np.clip((ke + 14.0 * reg_pi[self.wreg_ids]) / (ne + 14.0), 0.05, 0.95)
        self.mu8 = base_st2.logit(self.pi8)
        med_s = tr_sh5.groupby("language")["n"].median().to_dict()
        self.med_n = {l: float(med_s.get(l, 6.0)) for l in self.all_langs}

        tr_w = tr_sh_all[tr_sh_all["n"] >= 2].reset_index(drop=True)
        p_list = sorted(tr_w["painting"].unique().tolist())
        p_map, P = {p: i for i, p in enumerate(p_list)}, len(p_list)
        M_obs, M_n, M_sh, M_z = np.zeros((P, L), dtype=bool), np.zeros((P, L)), np.zeros((P, L)), np.zeros((P, L))
        ri, ci = tr_w["painting"].map(p_map).to_numpy(), tr_w["language"].map(self.lang_to_id).to_numpy()
        nv, pv = tr_w["n"].to_numpy(float), tr_w["p"].to_numpy(float)
        pv_adj = np.where(nv < 5.0, base_st2.sigmoid(base_st2.logit((nv * pv + 0.5) / (nv + 1.0)) + d_lo), pv)
        tp = (nv * pv_adj + 1.6 * self.pi8[ci]) / (nv + 1.6)
        M_obs[ri, ci], M_n[ri, ci], M_sh[ri, ci], M_z[ri, ci] = True, nv, tp - self.pi8[ci], base_st2.logit(tp) - self.mu8[ci]

        co, sq = M_obs.astype(float).T @ M_obs.astype(float), (M_sh ** 2).T @ M_obs.astype(float)
        raw_c = np.clip((M_sh.T @ M_sh) / np.sqrt(np.maximum(sq * sq.T, 1e-8)), -0.4, 1.0)
        ti, tj = np.triu_indices(L, k=1)
        vp = co[ti, tj] > 5.0
        mr = float(np.mean(raw_c[ti[vp], tj[vp]])) if np.any(vp) else 0.35
        p_corr = np.where(self.wreg_ids[:, None] == self.wreg_ids[None, :], min(0.86, mr * 1.25), mr)
        self.corr8 = np.clip((co * raw_c + 22.0 * p_corr) / (co + 22.0), 0.05, 0.99)
        np.fill_diagonal(self.corr8, 1.0)
        self.gamma_pw = np.clip(0.82 * self.corr8, 0.08, 0.85)

        Z_imp, row_m = M_z.copy(), M_z.sum(axis=1) / np.maximum(M_obs.sum(axis=1), 1.0)
        for j in range(L):
            miss, sib = ~M_obs[:, j], [c for c in range(L) if c != j and self.wreg_ids[c] == self.wreg_ids[j]]
            sc = M_obs[:, sib].sum(axis=1) if sib else np.zeros(P)
            sm = M_z[:, sib].sum(axis=1) / np.maximum(sc, 1.0) if sib else np.zeros(P)
            Z_imp[miss, j] = np.where(sc > 0, 0.55 * sm + 0.25 * row_m, 0.65 * row_m)[miss]
        for _ in range(4):
            u, sv, vt = np.linalg.svd(Z_imp, full_matrices=False)
            Z_imp = np.where(M_obs, M_z, (u[:, :7] * np.maximum(sv[:7] - sv[min(7, L - 1)], 0.0)) @ vt[:7, :])
        lw = LedoitWolf().fit(Z_imp)
        n_diag = np.array([
            float(np.mean(1.0 / (M_n[M_obs[:, j], j] * np.clip(self.pi8[j] + M_sh[M_obs[:, j], j], 0.05, 0.95) * (1.0 - np.clip(self.pi8[j] + M_sh[M_obs[:, j], j], 0.05, 0.95)))))
            if np.any(M_obs[:, j]) else 0.0 for j in range(L)
        ])
        ev, evec = np.linalg.eigh(lw.covariance_ - np.diag(0.32 * n_diag))
        self.Sigma8 = (evec * np.maximum(ev, 0.07)) @ evec.T

        v_idx = np.array([self.p_to_idx[p] for p in p_list], dtype=np.int64)
        V3, C32 = self.vis_3large[v_idx], self.color_32d[v_idx]
        self.svd128 = TruncatedSVD(n_components=128, random_state=seed).fit(V3)
        v128_raw = self.svd128.transform(V3)
        self.sc128 = StandardScaler().fit(v128_raw)
        X160, X3104 = np.concatenate([self.sc128.transform(v128_raw), C32], axis=1), np.concatenate([V3, 0.25 * C32], axis=1)
        z_glob = (M_z * M_n).sum(axis=1) / (M_n.sum(axis=1) + 4.0)
        self.glob_vis_ridge = RidgeCV(alphas=np.logspace(0.5, 4.0, 12)).fit(X3104, z_glob, sample_weight=np.maximum(M_obs.sum(axis=1), 1))
        zg_hat = self.glob_vis_ridge.predict(X3104)
        self.reg_vis_ridges, zr_hat = [], np.zeros((P, 8))
        for r in range(8):
            cols = np.flatnonzero(self.wreg_ids == r)
            mr_o = M_obs[:, cols].any(axis=1) if len(cols) > 0 else np.zeros(P, dtype=bool)
            if int(mr_o.sum()) >= 15:
                yr = (M_z[mr_o][:, cols] * M_n[mr_o][:, cols]).sum(axis=1) / np.maximum(M_n[mr_o][:, cols].sum(axis=1), 1.0) - zg_hat[mr_o]
                rr = RidgeCV(alphas=np.logspace(1.5, 4.2, 8)).fit(X160[mr_o], yr, sample_weight=M_n[mr_o][:, cols].sum(axis=1))
                self.reg_vis_ridges.append(rr)
                zr_hat[:, r] = rr.predict(X160)
            else:
                self.reg_vis_ridges.append(None)
        self.lang_vis_ridges = [
            Ridge(alpha=200.0).fit(X160[M_obs[:, j]], M_z[M_obs[:, j], j] - zg_hat[M_obs[:, j]] - 0.6 * zr_hat[M_obs[:, j], self.wreg_ids[j]], sample_weight=M_n[M_obs[:, j], j])
            if int(M_obs[:, j].sum()) >= 8 else None for j in range(L)
        ]
        return self

    def enrich(self, df_pairs: pd.DataFrame, pack: dict[str, np.ndarray], pt_inv: np.ndarray, group_col: str) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        L = self.L
        s_id, t_id = df_pairs["source_language"].map(self.lang_to_id).to_numpy(), df_pairs["target_language"].map(self.lang_to_id).to_numpy()
        p_s = df_pairs["source_p_positive"].to_numpy(float)
        n_s = base_st2.estimate_source_n(p_s, df_pairs["source_language"].to_numpy(), self.med_n).astype(float)
        uniq_g, g_inv = np.unique(df_pairs[group_col].to_numpy(), return_inverse=True)
        G, g2p = len(uniq_g), dict(zip(df_pairs[group_col], df_pairs["painting"]))
        g_vidx = np.array([self.p_to_idx[g2p[g]] for g in uniq_g], dtype=np.int64)

        V3_g, C32_g = self.vis_3large[g_vidx], self.color_32d[g_vidx]
        v128_g = self.sc128.transform(self.svd128.transform(V3_g)).astype(np.float32)
        X160_g = np.concatenate([v128_g, C32_g], axis=1)
        zg = self.glob_vis_ridge.predict(np.concatenate([V3_g, 0.25 * C32_g], axis=1))
        zr = np.column_stack([rr.predict(X160_g) if rr is not None else np.zeros(G) for rr in self.reg_vis_ridges])
        zl = np.column_stack([rj.predict(X160_g) if rj is not None else np.zeros(G) for rj in self.lang_vis_ridges])
        Z_vis = self.mu8[None, :] + 0.88 * (zg[:, None] + 0.60 * zr[:, self.wreg_ids] + 0.42 * zl)
        Q_vis = np.clip(base_st2.sigmoid(Z_vis), 0.015, 0.985)

        tp_s = np.clip((n_s * p_s + 1.6 * self.pi8[s_id]) / (n_s + 1.6), 1e-4, 1.0 - 1e-4)
        pw_prob = np.clip(base_st2.sigmoid(0.55 * Z_vis[g_inv, t_id] + 0.45 * self.mu8[t_id] + self.gamma_pw[s_id, t_id] * (base_st2.logit(tp_s) - 0.55 * Z_vis[g_inv, s_id] - 0.45 * self.mu8[s_id])), 0.015, 0.985)
        S_obs = np.zeros((G, L), dtype=bool)
        S_n, S_sh, S_z, S_tp, S_t2 = (np.zeros((G, L)) for _ in range(5))
        S_obs[g_inv, s_id], S_n[g_inv, s_id], S_tp[g_inv, s_id] = True, n_s, tp_s
        S_sh[g_inv, s_id], S_z[g_inv, s_id], S_t2[g_inv, s_id] = tp_s - self.pi8[s_id], base_st2.logit(tp_s) - self.mu8[s_id], 1.0 / (n_s * tp_s * (1.0 - tp_s))

        Q_corr, Q_gp, Q_surp = np.zeros((G, L)), np.zeros((G, L)), np.zeros((G, L))
        for g in range(G):
            ix = np.flatnonzero(S_obs[g])
            aw = (self.corr8[ix, :] ** 1.6) * np.sqrt(S_n[g, ix])[:, None]
            Q_corr[g] = np.clip(self.pi8 + (aw * S_sh[g, ix][:, None]).sum(axis=0) / (aw.sum(axis=0) + 2.6), 0.015, 0.985)
            sol = np.linalg.solve(self.Sigma8[np.ix_(ix, ix)] + np.diag(S_t2[g, ix] + 1e-4), self.Sigma8[ix, :])
            cm, cv = S_z[g, ix] @ sol, np.maximum(np.diag(self.Sigma8) - (self.Sigma8[ix, :] * sol).sum(axis=0), 0.02)
            Q_gp[g] = np.clip(base_st2.sigmoid((self.mu8 + cm) / np.sqrt(1.0 + (np.pi / 8.0) * cv)), 0.015, 0.985)
            Q_surp[g] = np.clip(base_st2.sigmoid(Z_vis[g] + 0.85 * (aw * (base_st2.logit(S_tp[g, ix]) - Z_vis[g, ix])[:, None]).sum(axis=0) / (aw.sum(axis=0) + 2.5)), 0.015, 0.985)

        uniq_pt = np.unique(g_inv * L + t_id)
        u_g, u_t, U = uniq_pt // L, uniq_pt % L, len(uniq_pt)
        pw_mean = np.bincount(pt_inv, weights=pw_prob, minlength=U) / np.maximum(np.bincount(pt_inv, minlength=U), 1)
        pk, wreg_u = dict(pack), self.wreg_ids[u_t]
        pk["reg_id"], pk["reg_oh"], pk["v64"] = wreg_u.astype(np.int64), np.eye(8, dtype=np.float32)[wreg_u], v128_g[u_g]
        src_l, src_f, pad = pk["src_lang_tok"], pk["src_feat_tok"].copy(), pk["src_pad_mask"]
        valid, c8_ut = (~pad).astype(np.float32), np.where(pad, 0.0, self.corr8[src_l, u_t[:, None]].astype(np.float32))
        src_f[:, :, 7] = c8_ut
        pk["src_feat_tok"] = src_f
        cw = valid * (np.clip(c8_ut, 0.02, 1.0) ** 1.75) * np.maximum(src_f[:, :, 5], 0.3)
        cws = np.maximum(cw.sum(axis=1), 1e-6)
        cw_sh = (cw * src_f[:, :, 3]).sum(axis=1) / cws
        cw_std = np.sqrt(np.maximum((cw * (src_f[:, :, 3] - cw_sh[:, None]) ** 2).sum(axis=1) / cws, 0.0))
        same_r8, afr_m = valid * (self.wreg_ids[src_l] == wreg_u[:, None]), valid * self.is_afr[src_l]
        sr_cnt, af_cnt = same_r8.sum(axis=1), afr_m.sum(axis=1)
        sr_sh = np.where(sr_cnt > 0, (same_r8 * src_f[:, :, 3]).sum(axis=1) / np.maximum(sr_cnt, 1.0), cw_sh)
        af_sh = np.where(af_cnt > 0, (afr_m * src_f[:, :, 3]).sum(axis=1) / np.maximum(af_cnt, 1.0), cw_sh)

        w8_pt = {
            "w8_prior": self.pi8[u_t], "w8_gp_corr_transfer": 0.55 * Q_gp[u_g, u_t] + 0.45 * Q_corr[u_g, u_t],
            "w8_vis3072_surprise_bridge": Q_surp[u_g, u_t], "w8_pairwise_mean_consensus": pw_mean,
        }
        w8_logits = np.column_stack([
            self.mu8[u_t], self.pi8[u_t], base_st2.logit(Q_corr[u_g, u_t]), base_st2.logit(Q_gp[u_g, u_t]),
            base_st2.logit(Q_vis[u_g, u_t]), base_st2.logit(Q_surp[u_g, u_t]), base_st2.logit(pw_mean),
        ]).astype(np.float32)
        p_anc = np.clip(0.35 * Q_gp[u_g, u_t] + 0.30 * Q_surp[u_g, u_t] + 0.20 * pw_mean + 0.15 * base_st2.sigmoid(pk["est_logits"][:, 13]), 0.02, 0.98)
        pk["anchor_logit"], pk["mu_t"] = base_st2.logit(p_anc).astype(np.float32), self.mu8[u_t].astype(np.float32)
        pk["est_logits"] = np.concatenate([pk["est_logits"], w8_logits], axis=1)
        pk["ms_stats"] = np.concatenate([pk["ms_stats"], np.nan_to_num(np.column_stack([cw_sh, cw_std, np.log1p(sr_cnt), sr_sh, np.log1p(af_cnt), af_sh, p_anc]), nan=0.0).astype(np.float32)], axis=1)
        return pk, w8_pt


@torch.no_grad()
def predict_neural_tta(model: nn.Module, gpu_d: dict[str, torch.Tensor], seed_v: int = 42, bs: int = 8192) -> np.ndarray:
    model.eval()
    n_tot = len(gpu_d["t_id"])
    if n_tot == 0:
        return np.empty(0, dtype=np.float64)
    gen, out = torch.Generator(device=gpu_d["t_id"].device).manual_seed(seed_v), np.zeros(n_tot, dtype=np.float64)
    for t_i, wt in enumerate((0.55, 0.15, 0.15, 0.15)):
        for b0 in range(0, n_tot, bs):
            sub = {k: v[b0 : min(n_tot, b0 + bs)] for k, v in gpu_d.items()}
            if t_i > 0:
                sub["x_vis"] = sub["x_vis"] + 0.018 * torch.randn(sub["x_vis"].shape, generator=gen, device=sub["x_vis"].device, dtype=sub["x_vis"].dtype)
                sm = sub["src_mask"].clone()
                drop = (torch.rand(sm.shape, generator=gen, device=sm.device) < 0.16) & (~sm) & ((~sm).sum(dim=1, keepdim=True) >= 3)
                sm_cand = sm | drop
                sub["src_mask"] = torch.where(((~sm_cand).sum(dim=1, keepdim=True) >= 2), sm_cand, sm)
            out[b0 : min(n_tot, b0 + bs)] += wt * torch.sigmoid(model(sub)).clamp(0.012, 0.988).cpu().numpy()
    return out


def train_global28_net(
    model: nn.Module, ctx: dict[str, object], wreg_ids: np.ndarray, seen_l: np.ndarray, seen_r8: np.ndarray,
    seed_val: int, epochs: int = 32, lr: float = 1.65e-3, anchor_state: dict[str, torch.Tensor] | None = None,
    anchor_l2: float = 0.0, w_override: torch.Tensor | None = None, iva_override: torch.Tensor | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, torch.Tensor]]:
    dev: torch.device = ctx["dev"]
    tr_g, inf_g, idx_itr, idx_out, p_t = ctx["tr_g"], ctx["inf_g"], ctx["itr"], ctx["out"], ctx["p"]
    idx_iva = iva_override if iva_override is not None else ctx["iva"]
    w_t = w_override if w_override is not None else ctx["w"]
    model = model.to(dev)
    ema = copy.deepcopy(model)
    opt_nn = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2.6e-2)
    bs = min(2048, max(256, len(idx_itr) // 16))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_nn, T_max=epochs, eta_min=lr * 0.04)
    gen = torch.Generator(device=dev).manual_seed(seed_val)
    best_loss, best_state = float("inf"), copy.deepcopy(ema.state_dict())

    for ep in range(epochs):
        model.train()
        perm = idx_itr[torch.randperm(len(idx_itr), generator=gen, device=dev)]
        for b0 in range(0, len(perm), bs):
            bi = perm[b0 : b0 + bs]
            sub = base_st2.slice_gpu_batch(tr_g, torch.cat([bi, bi], dim=0))
            sub["x_vis"] = sub["x_vis"] + 0.03 * torch.randn(sub["x_vis"].shape, generator=gen, device=dev, dtype=sub["x_vis"].dtype)
            l1, l2 = model(sub).chunk(2, dim=0)
            wb, pb = w_t[bi], p_t[bi]
            loss = 0.5 * (global28_neural_loss(l1, pb, wb) + global28_neural_loss(l2, pb, wb)) + 0.25 * base_st2.rdrop_kl_bits(l1, l2, wb)
            if anchor_state is not None and anchor_l2 > 0.0:
                loss = loss + anchor_l2 * sum((p - anchor_state[nm]).pow(2).sum() for nm, p in model.named_parameters())
            opt_nn.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt_nn.step()
            with torch.no_grad():
                for ep_p, mp_p in zip(ema.parameters(), model.parameters()):
                    ep_p.data.mul_(0.992).add_(mp_p.data, alpha=0.008)
        sched.step()
        if (ep + 1) % 2 == 0 or ep == epochs - 1:
            if anchor_state is None:
                impute_world8_embeddings(ema, seen_l, seen_r8, wreg_ids)
            ema.eval()
            if len(idx_iva) > 0:
                with torch.no_grad():
                    vl = float(global28_neural_loss(ema(base_st2.slice_gpu_batch(tr_g, idx_iva)), p_t[idx_iva], w_t[idx_iva]).item())
                if vl < best_loss:
                    best_loss, best_state = vl, copy.deepcopy(ema.state_dict())

    ema.load_state_dict(best_state)
    if anchor_state is None:
        impute_world8_embeddings(ema, seen_l, seen_r8, wreg_ids)
    st_cpu = {k: v.detach().cpu() for k, v in ema.state_dict().items()}
    return predict_neural_tta(ema, base_st2.slice_gpu_batch(tr_g, idx_out), seed_val + 7), predict_neural_tta(ema, inf_g, seed_val + 13), st_cpu


def build_ridge_and_tree_X(pk: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, int, int]:
    prob_c = base_st2.sigmoid(pk["est_logits"][:, [2, 3, 4, 5, 8, 9, 11, 13, 14, 21, 22, 23, 24, 25]]).astype(np.float32)
    v0 = pk["est_logits"].shape[1] + pk["ms_stats"].shape[1] + prob_c.shape[1]
    X_tree = np.concatenate([pk["est_logits"], pk["ms_stats"], prob_c, pk["v64"], pk["color"], pk["emo8_p"], pk["lang_oh"], pk["reg_oh"]], axis=1)
    key_sig = np.column_stack([pk["est_logits"][:, [5, 11, 13, 19, 22, 24, 25]], pk["ms_stats"][:, 1]])
    inter = (pk["reg_oh"][:, :, None] * key_sig[:, None, :]).reshape(len(pk["t_id"]), -1).astype(np.float32)
    return np.concatenate([X_tree, inter], axis=1), X_tree, v0, v0 + pk["v64"].shape[1] + pk["color"].shape[1]


def calibrate_prior_anchored(
    raw_q: np.ndarray, mu_prior: np.ndarray, p_true: np.ndarray, w_s: np.ndarray,
    abc0: tuple[float, float, float] = (1.0, 0.0, 0.0), pen_scale: float = 1.0,
) -> tuple[float, float, float]:
    if len(raw_q) < 45:
        return abc0
    z, (a0, b0, c0) = base_st2.logit(np.clip(raw_q, 0.006, 0.994)), abc0
    base_ll = booster.w_metrics(base_st2.sigmoid(a0 * z + b0 * mu_prior + c0), p_true, w_s)[0]
    res = opt.minimize(
        lambda x: booster.w_metrics(base_st2.sigmoid(x[0] * z + x[1] * mu_prior + x[2]), p_true, w_s)[0]
        + pen_scale * (0.045 * (x[0] - a0) ** 2 + 0.09 * (x[1] - b0) ** 2 + 0.11 * (x[2] - c0) ** 2),
        x0=np.array([a0, b0, c0]), bounds=[(0.78, 1.22), (-0.22, 0.30), (-0.20, 0.20)], method="L-BFGS-B",
    )
    cand = (float(res.x[0]), float(res.x[1]), float(res.x[2]))
    return cand if booster.w_metrics(base_st2.sigmoid(cand[0] * z + cand[1] * mu_prior + cand[2]), p_true, w_s)[0] < base_ll - 2e-5 else abc0


def write_global28_report(
    eval_preds: dict[str, np.ndarray], eval_df: pd.DataFrame, oof_gl: dict[str, float],
    oof_cb21: dict[str, float], oof_afr: dict[str, dict[str, float]], weights_info: dict[str, float], elapsed: float,
) -> list[dict[str, object]]:
    k_ev, n_ev, tl_ev = eval_df["k_target"].to_numpy(float), eval_df["n_target"].to_numpy(float), eval_df["target_language"].to_numpy()
    cb_m, af_m = np.isin(tl_ev, list(CODABENCH_21_SET)), np.isin(tl_ev, list(base_st2.AFRICAN_SET))
    u_langs = [l for l in sorted(np.unique(tl_ev)) if int(np.sum(tl_ev == l)) >= 5]
    rows = []
    for m_id, fam in GLOBAL28_MODEL_ORDER:
        q = eval_preds[m_id]
        gl_m, cb_v, af_v = base_st2.compute_metrics(q, k_ev, n_ev), base_st2.compute_metrics(q[cb_m], k_ev[cb_m], n_ev[cb_m]), base_st2.compute_metrics(q[af_m], k_ev[af_m], n_ev[af_m])
        macro_ll = float(np.mean([base_st2.logloss_bits(q[tl_ev == l], k_ev[tl_ev == l], n_ev[tl_ev == l]) for l in u_langs]))
        rows.append({
            "model_id": m_id, "family": fam, "oof_global28_bits": round(oof_gl.get(m_id, float("nan")), 5),
            "oof_codabench21_bits": round(oof_cb21.get(m_id, float("nan")), 5), "oof_african11_bits": round(oof_afr.get(m_id, {}).get("log_loss_bits", float("nan")), 5),
            "val_global28": gl_m, "val_macro_lang_bits": round(macro_ll, 5), "val_codabench21": cb_v, "val_african11": af_v,
        })
    rows.sort(key=lambda r: r["val_global28"]["log_loss_bits"])
    for rk, r in enumerate(rows, 1):
        r["rank"] = rk
    with open(base_st2.OUT_DIR / "leaderboard_st2_global28.json", "w", encoding="utf-8") as f:
        json.dump({"runtime_seconds": round(elapsed, 2), "ensemble_top_weights": weights_info, "leaderboard": rows}, f, indent=2)
    md = [
        "# ST2 Global-28 & Codabench-21 & African-11 Leaderboard", "",
        "| Rank | Model ID | OOF Glob28 | OOF CB21 | Val Glob28 ↓ | Val MacroLang ↓ | Val CB21 ↓ | Val Afr11 ↓ | Val Pearson ↑ |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        vg, vc, va = r["val_global28"], r["val_codabench21"], r["val_african11"]
        md.append(f"| {r['rank']} | `{r['model_id']}` | {r['oof_global28_bits']:.4f} | {r['oof_codabench21_bits']:.4f} | **{vg['log_loss_bits']:.4f}** | {r['val_macro_lang_bits']:.4f} | {vc['log_loss_bits']:.4f} | {va['log_loss_bits']:.4f} | {vg['pearson_r']:.4f} |")
    with open(base_st2.OUT_DIR / "leaderboard_st2_global28.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    return rows


def main() -> None:
    t0 = time.time()
    base_st2.seed_everything(base_st2.SEED)
    base_st2.OUT_DIR.mkdir(parents=True, exist_ok=True)
    base_st2.SUB_DIR.mkdir(parents=True, exist_ok=True)
    backup_csv, cur_csv = base_st2.SUB_DIR / "backup_booster_before_global28.csv", base_st2.SUB_DIR / "predictions.csv"
    if not backup_csv.exists() and cur_csv.exists():
        shutil.copy2(cur_csv, backup_csv)

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    devices = [torch.device(f"cuda:{i}") for i in range(n_gpus)] if n_gpus > 0 else [torch.device("cpu")]
    print(f"[Global28Breaker] Devices={[str(d) for d in devices]} | CPUs={base_st2.os.cpu_count()}")

    train_shares, train_shares_all, val_shares, train_emo8, tr_meta, painting_to_img, all_langs = base_st2.load_annotations()
    vis_cache = base_st2.load_visual_caches(painting_to_img, set(train_shares_all["painting"].unique()))
    dev_test_raw = pd.read_csv("phase_inputs/dev/st2_test.csv")
    dev_test = dev_test_raw.copy()
    lang_norm = {"arabic": "Arabic", "chinese": "Chinese", "english": "English"}
    for col in ("painting", "source_language", "target_language"):
        dev_test[col] = dev_test[col].astype(str).str.strip()
        if col != "painting":
            dev_test[col] = dev_test[col].replace(lang_norm)

    all_langs = sorted(set(all_langs) | set(dev_test["source_language"].unique()) | set(dev_test["target_language"].unique()))
    n_langs, wreg_ids = len(all_langs), np.array([LANG_TO_WREG.get(l, 7) for l in all_langs], dtype=np.int64)
    src_per_p = dev_test.groupby("painting")["source_language"].nunique().to_numpy()
    src_probs = dev_test["source_language"].value_counts(normalize=True).to_dict()
    merged_eval = dev_test.merge(val_shares[["painting", "language", "k", "n", "p"]], left_on=["painting", "target_language"], right_on=["painting", "language"], how="left").rename(columns={"k": "k_target", "n": "n_target", "p": "p_target"})
    valid_eval_mask = merged_eval["k_target"].notna().to_numpy()
    use_dev_slice = float(np.mean(valid_eval_mask)) > 0.50
    eval_df = merged_eval[valid_eval_mask].reset_index(drop=True) if use_dev_slice else base_st2.build_train_episodes(val_shares, src_per_p, n_repeats=2, seed=base_st2.SEED + 7)

    print(f"[Step 1/5] Generating x{N_SUBSETS} Global-28 Episodes & 5-Fold World8CulturalBridge...")
    tr_episodes = booster.build_stochastic_episodes(train_shares, src_per_p, src_probs, n_subsets=N_SUBSETS, seed=base_st2.SEED)
    full_eng = base_st2.BaseST2Engine(all_langs, vis_cache, devices[0]).fit(train_shares, train_shares_all, train_emo8, tr_meta, seed=base_st2.SEED)
    full_w8 = World8CulturalBridge(all_langs, vis_cache).fit(train_shares, train_shares_all, seed=base_st2.SEED)
    dev_preds, dev_pt_df, dev_pt_inv, dev_pack = full_eng.predict_all_and_extract(dev_test, group_col="painting")
    dev_pack, dev_w8_pt = full_w8.enrich(dev_test, dev_pack, dev_pt_inv, group_col="painting")
    if use_dev_slice:
        eval_preds, inf_pack, n_dv, eval_pt_inv, inf_w8_pt = {k: v[valid_eval_mask].copy() for k, v in dev_preds.items()}, dev_pack, len(dev_pt_df), None, dev_w8_pt
    else:
        eval_preds, _, eval_pt_inv, eval_pack = full_eng.predict_all_and_extract(eval_df, group_col="ep_key")
        eval_pack, ev_w8_pt = full_w8.enrich(eval_df, eval_pack, eval_pt_inv, group_col="ep_key")
        inf_pack, n_dv = booster.concat_packs([dev_pack, eval_pack]), len(dev_pt_df)
        inf_w8_pt = {k: np.concatenate([dev_w8_pt[k], ev_w8_pt[k]]) for k in dev_w8_pt}

    tr_p_uniq = np.array(sorted(train_shares["painting"].unique().tolist()))
    fold_pt_dfs, fold_packs, fold_base_pt, fold_w8_pt = [], [], {}, {k: [] for k in dev_w8_pt}
    pair_keys = [m for m, _ in base_st2.MODEL_ORDER[:7]]
    pair_acc_af, pair_acc_gl, pair_acc_cb = ({k: [[], [], []] for k in pair_keys} for _ in range(3))

    for fi, (in_idx, out_idx) in enumerate(GroupKFold(n_splits=5).split(tr_p_uniq, groups=tr_p_uniq)):
        in_p, out_p = set(tr_p_uniq[in_idx]), set(tr_p_uniq[out_idx])
        sub_sh5, sub_sha = train_shares[train_shares["painting"].isin(in_p)].reset_index(drop=True), train_shares_all[train_shares_all["painting"].isin(in_p)].reset_index(drop=True)
        out_ep = tr_episodes[tr_episodes["painting"].isin(out_p)].reset_index(drop=True)
        eng_f = base_st2.BaseST2Engine(all_langs, vis_cache, devices[0]).fit(sub_sh5, sub_sha, train_emo8[train_emo8["painting"].isin(in_p)].reset_index(drop=True), tr_meta[tr_meta["painting"].isin(in_p)].reset_index(drop=True), seed=base_st2.SEED + fi)
        w8_f = World8CulturalBridge(all_langs, vis_cache).fit(sub_sh5, sub_sha, seed=base_st2.SEED + fi)
        f_preds, f_pt_df, f_pt_inv, f_pack = eng_f.predict_all_and_extract(out_ep, group_col="ep_key")
        f_pack, f_w8 = w8_f.enrich(out_ep, f_pack, f_pt_inv, group_col="ep_key")
        f_pt_df["fold"] = fi
        af_ep, cb_ep = out_ep["target_language"].isin(base_st2.AFRICAN_SET).to_numpy(), out_ep["target_language"].isin(CODABENCH_21_SET).to_numpy()
        kt_ep, nt_ep = out_ep["k_target"].to_numpy(float), out_ep["n_target"].to_numpy(float)
        for pk_m in pair_keys:
            for acc, msk in ((pair_acc_gl, slice(None)), (pair_acc_cb, cb_ep), (pair_acc_af, af_ep)):
                acc[pk_m][0].append(f_preds[pk_m][msk])
                acc[pk_m][1].append(kt_ep[msk])
                acc[pk_m][2].append(nt_ep[msk])
        _, first_pos = np.unique(f_pt_inv, return_index=True)
        for m_name, arr in f_preds.items():
            fold_base_pt.setdefault(m_name, []).append(arr[first_pos])
        for k_w8, arr_w8 in f_w8.items():
            fold_w8_pt[k_w8].append(arr_w8)
        fold_pt_dfs.append(f_pt_df)
        fold_packs.append(f_pack)

    tr_pt_df, tr_pack = pd.concat(fold_pt_dfs, ignore_index=True), booster.concat_packs(fold_packs)
    tr_oof: dict[str, np.ndarray] = {k: np.concatenate(v) for k, v in fold_base_pt.items()}
    n_tr, n_inf = len(tr_pt_df), len(inf_pack["t_id"])

    def register_pt(m_id: str, oof_pt: np.ndarray, inf_pt: np.ndarray) -> None:
        oc, ic = np.clip(oof_pt, 0.012, 0.988), np.clip(inf_pt, 0.012, 0.988)
        tr_oof[m_id] = oc
        dev_preds[m_id] = ic[:n_dv][dev_pt_inv]
        eval_preds[m_id] = dev_preds[m_id][valid_eval_mask].copy() if use_dev_slice else ic[n_dv:][eval_pt_inv]

    for k_w8 in inf_w8_pt:
        register_pt(k_w8, np.concatenate(fold_w8_pt[k_w8]), inf_w8_pt[k_w8])

    grp_pt = tr_pt_df.groupby(["painting", "target_language"], sort=False)
    pt_rank, pt_cnt = grp_pt.cumcount().to_numpy(), grp_pt["t_id"].transform("count").to_numpy()
    k_tr, n_cnt_tr, p_tr = tr_pt_df["k_target"].to_numpy(float), tr_pt_df["n_target"].to_numpy(float), tr_pt_df["p_target"].to_numpy(float)
    mult_tr, folds_tr, t_id_tr, wreg_tr = tr_pt_df["mult"].to_numpy(float), tr_pt_df["fold"].to_numpy(), tr_pack["t_id"], tr_pack["reg_id"]
    tr_paintings_col = tr_pt_df["painting"].to_numpy()
    is_afr_tr, is_cb21_tr = tr_pt_df["target_language"].isin(base_st2.AFRICAN_SET).to_numpy(), tr_pt_df["target_language"].isin(CODABENCH_21_SET).to_numpy()

    l_cnt = np.bincount(t_id_tr, minlength=n_langs).astype(float)
    lang_bal = np.clip((float(np.median(l_cnt[l_cnt > 0])) / np.maximum(l_cnt, 60.0)) ** 0.50, 0.45, 2.8)
    lang_prio = np.array([1.35 if (l in CODABENCH_21_SET or l in base_st2.AFRICAN_SET) else 0.85 for l in all_langs])
    w_pt = mult_tr / np.maximum(pt_cnt, 1.0)
    w_macro = w_pt * lang_bal[t_id_tr] * lang_prio[t_id_tr]
    w_fit_28 = mult_tr * (n_cnt_tr / (n_cnt_tr + 4.0)) * lang_bal[t_id_tr] * lang_prio[t_id_tr]
    y_lo8 = base_st2.logit((k_tr + 1.2 * tr_pack["est_logits"][:, 20]) / (n_cnt_tr + 1.2))

    print(f"[Step 2/5] Training Global-28 Tabular Models on {n_tr:,} OOF rows...")
    X_tr_rg, X_tr_tr, vc0, vc1 = build_ridge_and_tree_X(tr_pack)
    X_inf_rg, X_inf_tr, _, _ = build_ridge_and_tree_X(inf_pack)
    oof_17, inf_17, oof_rg, inf_rg = np.zeros(n_tr), np.zeros(n_inf), np.zeros(n_tr), np.zeros(n_inf)
    oof_18, inf_18, oof_gb, inf_gb = np.zeros(n_tr), np.zeros(n_inf), np.zeros(n_tr), np.zeros(n_inf)
    oof_19, inf_19, oof_et, inf_et = np.zeros(n_tr), np.zeros(n_inf), np.zeros(n_tr), np.zeros(n_inf)

    for fi in range(5):
        m_in, m_out = folds_tr != fi, folds_tr == fi
        sc_r = StandardScaler().fit(X_tr_rg[m_in])
        Xi_s, Xo_s, Xf_s = sc_r.transform(X_tr_rg[m_in]), sc_r.transform(X_tr_rg[m_out]), sc_r.transform(X_inf_rg)
        r_lo = RidgeCV(alphas=np.logspace(1.5, 5.0, 14)).fit(Xi_s, y_lo8[m_in], sample_weight=w_fit_28[m_in])
        r_pr = RidgeCV(alphas=np.logspace(1.5, 5.0, 14)).fit(Xi_s, p_tr[m_in], sample_weight=w_fit_28[m_in])
        p_lo_o, p_lo_i = base_st2.sigmoid(r_lo.predict(Xo_s)), base_st2.sigmoid(r_lo.predict(Xf_s))
        oof_17[m_out], inf_17 = p_lo_o, inf_17 + p_lo_i / 5.0
        oof_rg[m_out] = 0.60 * p_lo_o + 0.40 * np.clip(r_pr.predict(Xo_s), 0.015, 0.985)
        inf_rg += (0.60 * p_lo_i + 0.40 * np.clip(r_pr.predict(Xf_s), 0.015, 0.985)) / 5.0

        in_p_arr = np.unique(tr_paintings_col[m_in])
        rng_f = np.random.default_rng(base_st2.SEED + 60 + fi)
        rng_f.shuffle(in_p_arr)
        m_iva = m_in & np.isin(tr_paintings_col, list(set(in_p_arr[: max(1, int(0.15 * len(in_p_arr)))].tolist())))
        m_itr = m_in & (~m_iva)
        X_itr = X_tr_tr[m_itr].copy()
        X_itr[:, vc0:vc1] += rng_f.normal(0.0, 0.035, size=(int(m_itr.sum()), vc1 - vc0)).astype(np.float32) * (np.std(X_itr[:, vc0:vc1], axis=0, keepdims=True) + 1e-6)

        gb_o, gb_i = np.zeros(int(m_out.sum())), np.zeros(n_inf)
        for ci, (max_it, lr_g, mln, msl, l2g, mf) in enumerate(GLOBAL_GBDT_CFGS):
            kw, is_lo = ({"max_features": mf} if booster.HAS_HGB_MAX_FEAT else {}), (ci >= 3)
            gb = HistGradientBoostingRegressor(max_iter=150, learning_rate=lr_g, max_leaf_nodes=mln, min_samples_leaf=msl, l2_regularization=l2g, early_stopping=False, warm_start=True, random_state=base_st2.SEED + 100 * fi + ci, **kw)
            best_vl, stale, best_po, best_pi = float("inf"), 0, None, None
            for step_it in range(150, max_it + 1, 150):
                gb.max_iter = step_it
                gb.fit(X_itr, y_lo8[m_itr] if is_lo else p_tr[m_itr], sample_weight=w_fit_28[m_itr])
                va_p = base_st2.sigmoid(gb.predict(X_tr_tr[m_iva])) if is_lo else np.clip(gb.predict(X_tr_tr[m_iva]), 0.015, 0.985)
                vl = booster.w_metrics(va_p, p_tr[m_iva], w_macro[m_iva])[0]
                if best_po is None or vl < best_vl - 2e-5:
                    best_vl, stale = vl, 0
                    best_po = base_st2.sigmoid(gb.predict(X_tr_tr[m_out])) if is_lo else np.clip(gb.predict(X_tr_tr[m_out]), 0.015, 0.985)
                    best_pi = base_st2.sigmoid(gb.predict(X_inf_tr)) if is_lo else np.clip(gb.predict(X_inf_tr), 0.015, 0.985)
                else:
                    stale += 1
                    if stale >= 2:
                        break
            if ci == 0:
                oof_18[m_out], inf_18 = best_po, inf_18 + best_pi / 5.0
            gb_o += best_po / len(GLOBAL_GBDT_CFGS)
            gb_i += best_pi / len(GLOBAL_GBDT_CFGS)
        oof_gb[m_out], inf_gb = gb_o, inf_gb + gb_i / 5.0

        et_o, et_i, w_tot_t = np.zeros(int(m_out.sum())), np.zeros(n_inf), 0.0
        for s in range(N_SUBSETS):
            ms, is_lo = m_in & (pt_rank == (s % pt_cnt)), (s >= N_SUBSETS // 2)
            ys = y_lo8[ms] if is_lo else p_tr[ms]
            ets = ExtraTreesRegressor(n_estimators=180, max_features=0.45, min_samples_leaf=10 + 2 * (s % 3), max_depth=17, n_jobs=-1, random_state=base_st2.SEED + 300 + 20 * fi + s).fit(X_tr_tr[ms], ys, sample_weight=w_fit_28[ms])
            rfs = RandomForestRegressor(n_estimators=130, max_features=0.42, min_samples_leaf=12, max_depth=16, max_samples=0.78, n_jobs=-1, random_state=base_st2.SEED + 500 + 20 * fi + s).fit(X_tr_tr[ms], ys, sample_weight=w_fit_28[ms])
            po_e = base_st2.sigmoid(ets.predict(X_tr_tr[m_out])) if is_lo else np.clip(ets.predict(X_tr_tr[m_out]), 0.015, 0.985)
            pi_e = base_st2.sigmoid(ets.predict(X_inf_tr)) if is_lo else np.clip(ets.predict(X_inf_tr), 0.015, 0.985)
            po_r = base_st2.sigmoid(rfs.predict(X_tr_tr[m_out])) if is_lo else np.clip(rfs.predict(X_tr_tr[m_out]), 0.015, 0.985)
            pi_r = base_st2.sigmoid(rfs.predict(X_inf_tr)) if is_lo else np.clip(rfs.predict(X_inf_tr), 0.015, 0.985)
            if s < 2:
                oof_19[m_out] += 0.5 * po_e
                inf_19 += 0.5 * pi_e / 5.0
            et_o += po_e + 0.8 * po_r
            et_i += pi_e + 0.8 * pi_r
            w_tot_t += 1.8
        oof_et[m_out], inf_et = et_o / w_tot_t, inf_et + (et_i / w_tot_t) / 5.0

    register_pt("st2_17_multimodal_ridge_logodds", oof_17, inf_17)
    register_pt("st2_18_hist_gbdt_multimodal", oof_18, inf_18)
    register_pt("st2_19_random_forest_extratrees_multimodal", oof_19, inf_19)
    register_pt("global_deep_ridge_logodds", oof_rg, inf_rg)
    register_pt("global_deep_hist_gbdt", oof_gb, inf_gb)
    register_pt("global_deep_extratrees", oof_et, inf_et)

    print(f"[Step 3/5] Training 60 Global-28 Neural Nets + 8 World Regional Specialists on {len(devices)} GPU(s)...")
    x_src_tr = np.concatenate([tr_pack["est_logits"], tr_pack["ms_stats"]], axis=1)
    x_vis_tr = np.concatenate([tr_pack["v64"], tr_pack["color"], tr_pack["emo8_p"], tr_pack["est_logits"][:, 10:18]], axis=1)
    d_src, d_vis = x_src_tr.shape[1], x_vis_tr.shape[1]
    nn_oof, nn_inf = [np.zeros(n_tr) for _ in range(4)], [np.zeros(n_inf) for _ in range(4)]
    oof_w8_nn, inf_w8_nn = np.zeros(n_tr), np.zeros(n_inf)

    for fi in range(5):
        m_in, m_out = folds_tr != fi, folds_tr == fi
        in_p_arr = np.unique(tr_paintings_col[m_in])
        np.random.default_rng(base_st2.SEED + 700 + fi).shuffle(in_p_arr)
        is_iva = m_in & np.isin(tr_paintings_col, list(set(in_p_arr[: max(1, int(0.14 * len(in_p_arr)))].tolist())))
        is_itr = m_in & (~is_iva)
        seen_l, seen_r8 = np.bincount(t_id_tr[is_itr], minlength=n_langs) >= 10, np.bincount(wreg_tr[is_itr], minlength=8) >= 10
        sc_d = {"src": StandardScaler().fit(x_src_tr[m_in]), "vis": StandardScaler().fit(x_vis_tr[m_in])}
        ctxs = {
            d: {
                "dev": d, "tr_g": base_st2.pack_to_gpu_tensors(tr_pack, sc_d, d), "inf_g": base_st2.pack_to_gpu_tensors(inf_pack, sc_d, d),
                "itr": torch.tensor(np.flatnonzero(is_itr), dtype=torch.long, device=d), "iva": torch.tensor(np.flatnonzero(is_iva), dtype=torch.long, device=d),
                "out": torch.tensor(np.flatnonzero(m_out), dtype=torch.long, device=d), "p": torch.tensor(p_tr, dtype=torch.float32, device=d), "w": torch.tensor(w_fit_28, dtype=torch.float32, device=d),
            } for d in devices
        }
        job_q: queue.Queue[tuple[int, int, nn.Module, int]] = queue.Queue()
        for si in range(3):
            builders = [
                lambda: upgrade_net_world8(base_st2.ResidualMLPNet(d_src + d_vis, n_langs)),
                lambda: upgrade_net_world8(base_st2.GatedMultimodalGMUNet(d_src, d_vis, n_langs)),
                lambda: upgrade_net_world8(base_st2.FiLMCulturalColorNet(d_src, d_vis, n_langs)),
                lambda: upgrade_net_world8(base_st2.SetTransformerCrossAttnGMUNet(d_vis, d_src, n_langs)),
            ]
            for ai, b_fn in enumerate(builders):
                sv = base_st2.SEED + 1000 + 100 * fi + 20 * si + ai
                base_st2.seed_everything(sv)
                job_q.put((ai, si, b_fn(), sv))

        saved_states: dict[int, dict[str, torch.Tensor]] = {}

        def gpu_worker_gl(dev_w: torch.device) -> list[tuple[int, int, np.ndarray, np.ndarray, dict[str, torch.Tensor]]]:
            out_w = []
            while True:
                try:
                    ai_w, si_w, mod_w, sv_w = job_q.get_nowait()
                except queue.Empty:
                    break
                with (torch.cuda.device(dev_w) if dev_w.type == "cuda" else contextlib.nullcontext()):
                    po, pi, st = train_global28_net(mod_w, ctxs[dev_w], wreg_ids, seen_l, seen_r8, sv_w)
                out_w.append((ai_w, si_w, po, pi, st))
            return out_w

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as ex:
            for w_res in ex.map(gpu_worker_gl, devices):
                for ai_w, si_w, po, pi, st in w_res:
                    nn_oof[ai_w][m_out] += po / 3.0
                    nn_inf[ai_w] += pi / 15.0
                    if si_w == 0 and ai_w in (2, 3):
                        saved_states[ai_w] = st

        reg_q: queue.Queue[tuple[int, int, int]] = queue.Queue()
        for r_i in range(8):
            for ai_sp in (2, 3):
                reg_q.put((r_i, ai_sp, base_st2.SEED + 3000 + 50 * fi + 2 * r_i + ai_sp))

        def gpu_worker_rg(dev_w: torch.device) -> list[tuple[int, np.ndarray, np.ndarray]]:
            res_r = []
            while True:
                try:
                    r_i, ai_sp, sv_r = reg_q.get_nowait()
                except queue.Empty:
                    break
                mod_sp = upgrade_net_world8(base_st2.FiLMCulturalColorNet(d_src, d_vis, n_langs) if ai_sp == 2 else base_st2.SetTransformerCrossAttnGMUNet(d_vis, d_src, n_langs))
                mod_sp.load_state_dict(saved_states[ai_sp])
                anc_gpu = {k: v.to(dev_w) for k, v in saved_states[ai_sp].items()}
                w_sp_t = torch.tensor(w_fit_28 * np.where(wreg_tr == r_i, 6.0, 0.18), dtype=torch.float32, device=dev_w)
                iva_r_np = np.flatnonzero(is_iva & (wreg_tr == r_i))
                iva_r_t = torch.tensor(iva_r_np if len(iva_r_np) >= 20 else np.flatnonzero(is_iva), dtype=torch.long, device=dev_w)
                with (torch.cuda.device(dev_w) if dev_w.type == "cuda" else contextlib.nullcontext()):
                    po, pi, _ = train_global28_net(mod_sp, ctxs[dev_w], wreg_ids, seen_l, seen_r8, sv_r, epochs=9, lr=3.6e-4, anchor_state=anc_gpu, anchor_l2=6e-3, w_override=w_sp_t, iva_override=iva_r_t)
                res_r.append((r_i, po, pi))
            return res_r

        out_wreg, inf_wreg = wreg_tr[m_out], inf_pack["reg_id"]
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as ex:
            for r_res in ex.map(gpu_worker_rg, devices):
                for r_i, po, pi in r_res:
                    if np.any(out_wreg == r_i):
                        oof_w8_nn[np.flatnonzero(m_out)[out_wreg == r_i]] += 0.50 * po[out_wreg == r_i]
                    if np.any(inf_wreg == r_i):
                        inf_w8_nn[inf_wreg == r_i] += 0.50 * pi[inf_wreg == r_i] / 5.0

    for ai, m_id in enumerate(("st2_22_neural_residual_mlp_rdrop", "st2_23_neural_gated_multimodal_gmu", "st2_24_neural_film_cultural_color_net", "st2_25_neural_set_transformer_cross_attn")):
        register_pt(m_id, nn_oof[ai], nn_inf[ai])

    Q_nn_tr, Q_nn_inf = np.column_stack(nn_oof), np.column_stack(nn_inf)
    oof_dnn, inf_dnn = np.zeros(n_tr), np.zeros(n_inf)
    for fi in range(5):
        m_in, m_out = folds_tr != fi, folds_tr == fi
        w_nn = booster.fit_simplex(Q_nn_tr[m_in], p_tr[m_in], w_macro[m_in], l2_reg=1.5e-3)
        oof_dnn[m_out] = 0.65 * (Q_nn_tr[m_out] @ w_nn) + 0.35 * base_st2.sigmoid(base_st2.logit(Q_nn_tr[m_out]) @ w_nn)
        inf_dnn += (0.65 * (Q_nn_inf @ w_nn) + 0.35 * base_st2.sigmoid(base_st2.logit(Q_nn_inf) @ w_nn)) / 5.0
    register_pt("global_deep_neural_60nets", oof_dnn, inf_dnn)

    print("[Step 4/5] Finalizing 8 World Regional Hybrid Specialists...")
    meta_keys = ["w8_gp_corr_transfer", "w8_vis3072_surprise_bridge", "w8_pairwise_mean_consensus", "st2_11_gaussian_process_ledoit_wolf_mvn", "st2_20_hierarchical_8emotions_kl_bridge", "global_deep_ridge_logodds", "global_deep_hist_gbdt", "global_deep_extratrees", "global_deep_neural_60nets"]
    _, dv_u_idx = np.unique(dev_pt_inv, return_index=True)
    P_m_tr = np.column_stack([tr_oof[k] for k in meta_keys] + [oof_w8_nn])
    P_m_inf = np.column_stack([np.concatenate([dev_preds[k][dv_u_idx], np.empty(0) if use_dev_slice else eval_preds[k][np.unique(eval_pt_inv, return_index=True)[1]]]) for k in meta_keys] + [inf_w8_nn])
    X_sp_tr = np.column_stack([P_m_tr, base_st2.logit(np.clip(P_m_tr, 0.01, 0.99)), tr_pack["emo8_p"], tr_pack["lang_oh"], tr_pack["reg_oh"]])
    X_sp_inf = np.column_stack([P_m_inf, base_st2.logit(np.clip(P_m_inf, 0.01, 0.99)), inf_pack["emo8_p"], inf_pack["lang_oh"], inf_pack["reg_oh"]])

    oof_26, inf_26, oof_w8_sp, inf_w8_sp = np.zeros(n_tr), np.zeros(n_inf), np.zeros(n_tr), np.zeros(n_inf)
    anc_tr, anc_inf = 0.38 * oof_et + 0.32 * oof_gb + 0.30 * oof_dnn, 0.38 * inf_et + 0.32 * inf_gb + 0.30 * inf_dnn
    for fi in range(5):
        m_in, m_out = folds_tr != fi, folds_tr == fi
        sc_s = StandardScaler().fit(X_sp_tr[m_in])
        Xs_in, Xs_inf = sc_s.transform(X_sp_tr[m_in]), sc_s.transform(X_sp_inf)
        for r_i in range(8):
            w_sp = w_fit_28[m_in] * np.where(wreg_tr[m_in] == r_i, 6.0, 0.22)
            rr = RidgeCV(alphas=np.logspace(2.0, 5.0, 10)).fit(Xs_in, p_tr[m_in], sample_weight=w_sp)
            rg = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.025, max_leaf_nodes=15, min_samples_leaf=85, l2_regularization=18.0, random_state=base_st2.SEED + 800 + 10 * fi + r_i).fit(Xs_in, p_tr[m_in], sample_weight=w_sp)
            lam = len(np.unique(tr_paintings_col[m_in & (wreg_tr == r_i)])) / (len(np.unique(tr_paintings_col[m_in & (wreg_tr == r_i)])) + 75.0)
            ro_m, ri_m = m_out & (wreg_tr == r_i), inf_pack["reg_id"] == r_i
            if np.any(ro_m):
                Xo = sc_s.transform(X_sp_tr[ro_m])
                pcomb = 0.50 * oof_w8_nn[ro_m] + 0.25 * np.clip(rr.predict(Xo), 0.015, 0.985) + 0.25 * np.clip(rg.predict(Xo), 0.015, 0.985)
                oof_26[ro_m], oof_w8_sp[ro_m] = pcomb, (1.0 - 0.70 * lam) * anc_tr[ro_m] + (0.70 * lam) * pcomb
            if np.any(ri_m):
                Xi = Xs_inf[ri_m]
                pcomb_i = 0.50 * inf_w8_nn[ri_m] + 0.25 * np.clip(rr.predict(Xi), 0.015, 0.985) + 0.25 * np.clip(rg.predict(Xi), 0.015, 0.985)
                inf_26[ri_m] += pcomb_i / 5.0
                inf_w8_sp[ri_m] += ((1.0 - 0.70 * lam) * anc_inf[ri_m] + (0.70 * lam) * pcomb_i) / 5.0
    register_pt("st2_26_regional_african_specialists_4regions", oof_26, inf_26)
    register_pt("world8_regional_specialists", oof_w8_sp, inf_w8_sp)

    print("[Step 5/5] Optimizing Nested-OOF Hierarchical Simplex & Prior-Anchored Calibration...")
    ens_ids = [
        "w8_prior", "st2_09_multisource_annotator_n_weighted", "st2_10_multisource_pearson_affinity_matrix",
        "st2_11_gaussian_process_ledoit_wolf_mvn", "st2_12_svd_low_rank_matrix_completion", "st2_13_collaborative_painting_knn",
        "st2_15_vision_only_3large_svd_ridge", "st2_20_hierarchical_8emotions_kl_bridge", "st2_21_stilts_art_style_genre_bridge",
        "w8_gp_corr_transfer", "w8_vis3072_surprise_bridge", "w8_pairwise_mean_consensus", "global_deep_ridge_logodds",
        "global_deep_hist_gbdt", "global_deep_extratrees", "st2_22_neural_residual_mlp_rdrop", "st2_23_neural_gated_multimodal_gmu",
        "st2_24_neural_film_cultural_color_net", "st2_25_neural_set_transformer_cross_attn", "global_deep_neural_60nets", "world8_regional_specialists",
    ]
    Q_tr = np.column_stack([tr_oof[m] for m in ens_ids])
    Q_dv = np.column_stack([dev_preds[m][dv_u_idx] for m in ens_ids])
    Q_inf = Q_dv if use_dev_slice else np.vstack([Q_dv, np.column_stack([eval_preds[m][np.unique(eval_pt_inv, return_index=True)[1]] for m in ens_ids])])
    Z_tr, Z_inf = base_st2.logit(np.clip(Q_tr, 0.008, 0.992)), base_st2.logit(np.clip(Q_inf, 0.008, 0.992))
    mu8_tr, mu8_inf, t_id_inf, wreg_inf = tr_pack["mu_t"].astype(float), inf_pack["mu_t"].astype(float), inf_pack["t_id"], inf_pack["reg_id"]
    inf_is_af = np.isin(t_id_inf, np.flatnonzero([l in base_st2.AFRICAN_SET for l in all_langs]))

    oof_27, inf_27, oof_28_af, inf_28_af, oof_28_gl, inf_28_gl = (np.zeros(n_tr if i % 2 == 0 else n_inf) for i in range(6))
    w_glob_acc = np.zeros(len(ens_ids))

    def fit_hier_pool(m_sub: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray]:
        wgl = booster.fit_simplex(Q_tr[m_sub], p_tr[m_sub], w_macro[m_sub], l2_reg=8e-4)
        wgg = booster.fit_simplex(Z_tr[m_sub], p_tr[m_sub], w_macro[m_sub], w_prior=wgl, is_logit=True, l2_reg=1e-3)
        waf_l = booster.fit_simplex(Q_tr[m_sub & is_afr_tr], p_tr[m_sub & is_afr_tr], w_pt[m_sub & is_afr_tr], w_prior=wgl, l2_reg=1.2e-3)
        waf_g = booster.fit_simplex(Z_tr[m_sub & is_afr_tr], p_tr[m_sub & is_afr_tr], w_pt[m_sub & is_afr_tr], w_prior=wgg, is_logit=True, l2_reg=1.5e-3)
        wrl, wrg = [], []
        for r in range(8):
            mr = m_sub & (wreg_tr == r)
            np_r = len(np.unique(tr_paintings_col[mr]))
            p_l = waf_l if r in (1, 2, 3) else (0.5 * waf_l + 0.5 * wgl if r == 0 else wgl)
            p_g = waf_g if r in (1, 2, 3) else (0.5 * waf_g + 0.5 * wgg if r == 0 else wgg)
            if np_r >= 25:
                rl = booster.fit_simplex(Q_tr[mr], p_tr[mr], w_macro[mr], w_prior=p_l, l2_reg=2.2 / np_r)
                rg = booster.fit_simplex(Z_tr[mr], p_tr[mr], w_macro[mr], w_prior=p_g, is_logit=True, l2_reg=2.8 / np_r)
                s_r = np_r / (np_r + 60.0)
                wrl.append(s_r * rl + (1.0 - s_r) * p_l)
                wrg.append(s_r * rg + (1.0 - s_r) * p_g)
            else:
                wrl.append(p_l)
                wrg.append(p_g)
        wtl, wtg = [], []
        for t in range(n_langs):
            r, mt = wreg_ids[t], m_sub & (t_id_tr == t)
            np_t = len(np.unique(tr_paintings_col[mt]))
            if np_t >= 45:
                tl = booster.fit_simplex(Q_tr[mt], p_tr[mt], w_pt[mt], w_prior=wrl[r], l2_reg=4.0 / np_t)
                tg = booster.fit_simplex(Z_tr[mt], p_tr[mt], w_pt[mt], w_prior=wrg[r], is_logit=True, l2_reg=4.5 / np_t)
                s_t = 0.40 * (np_t / (np_t + 90.0))
                wtl.append(s_t * tl + (1.0 - s_t) * wrl[r])
                wtg.append(s_t * tg + (1.0 - s_t) * wrg[r])
            else:
                wtl.append(wrl[r])
                wtg.append(wrg[r])
        return wgl, wtl, wtg, waf_l, waf_g

    for fi in range(5):
        m_in, m_out = folds_tr != fi, folds_tr == fi
        wgl, wtl, wtg, waf_l, waf_g = fit_hier_pool(m_in)
        wot_l = booster.fit_simplex(Q_tr[m_in & (~is_afr_tr)], p_tr[m_in & (~is_afr_tr)], w_pt[m_in & (~is_afr_tr)], w_prior=wgl, l2_reg=1.5e-3)
        w_glob_acc += wgl / 5.0
        oof_27[m_out] = np.where(is_afr_tr[m_out], Q_tr[m_out] @ waf_l, Q_tr[m_out] @ wot_l)
        inf_27 += np.where(inf_is_af, Q_inf @ waf_l, Q_inf @ wot_l) / 5.0

        nest_gl, nest_af = np.zeros(n_tr), np.zeros(n_tr)
        for fj in [f for f in range(5) if f != fi]:
            ni, no = m_in & (folds_tr != fj), m_in & (folds_tr == fj)
            _, ntl, ntg, n_afl, n_afg = fit_hier_pool(ni)
            for t in range(n_langs):
                mt_o = no & (t_id_tr == t)
                if np.any(mt_o):
                    nest_gl[mt_o] = 0.62 * (Q_tr[mt_o] @ ntl[t]) + 0.38 * base_st2.sigmoid(Z_tr[mt_o] @ ntg[t])
                    nest_af[mt_o] = 0.50 * (Q_tr[mt_o] @ n_afl) + 0.25 * base_st2.sigmoid(Z_tr[mt_o] @ n_afg) + 0.25 * nest_gl[mt_o]

        abc_g = calibrate_prior_anchored(nest_gl[m_in], mu8_tr[m_in], p_tr[m_in], w_macro[m_in], pen_scale=0.6)
        abc_af = calibrate_prior_anchored(nest_af[m_in & is_afr_tr], mu8_tr[m_in & is_afr_tr], p_tr[m_in & is_afr_tr], w_pt[m_in & is_afr_tr], pen_scale=0.8)
        abc_r = [
            calibrate_prior_anchored(nest_gl[m_in & (wreg_tr == r)], mu8_tr[m_in & (wreg_tr == r)], p_tr[m_in & (wreg_tr == r)], w_macro[m_in & (wreg_tr == r)], abc0=abc_g, pen_scale=95.0 / max(len(np.unique(tr_paintings_col[m_in & (wreg_tr == r)])), 25))
            for r in range(8)
        ]

        for t in range(n_langs):
            r, mt_o, mt_i, is_af_t = wreg_ids[t], m_out & (t_id_tr == t), t_id_inf == t, (all_langs[t] in base_st2.AFRICAN_SET)
            ar, br, cr = abc_r[r]
            if np.any(mt_o):
                raw_o = 0.62 * (Q_tr[mt_o] @ wtl[t]) + 0.38 * base_st2.sigmoid(Z_tr[mt_o] @ wtg[t])
                oof_28_gl[mt_o] = base_st2.sigmoid(ar * base_st2.logit(np.clip(raw_o, 0.006, 0.994)) + br * mu8_tr[mt_o] + cr)
                raw_af_o = 0.50 * (Q_tr[mt_o] @ waf_l) + 0.25 * base_st2.sigmoid(Z_tr[mt_o] @ waf_g) + 0.25 * raw_o
                oof_28_af[mt_o] = base_st2.sigmoid(abc_af[0] * base_st2.logit(np.clip(raw_af_o, 0.006, 0.994)) + abc_af[1] * mu8_tr[mt_o] + abc_af[2]) if is_af_t else oof_28_gl[mt_o]
            if np.any(mt_i):
                raw_i = 0.62 * (Q_inf[mt_i] @ wtl[t]) + 0.38 * base_st2.sigmoid(Z_inf[mt_i] @ wtg[t])
                q_gl_i = base_st2.sigmoid(ar * base_st2.logit(np.clip(raw_i, 0.006, 0.994)) + br * mu8_inf[mt_i] + cr)
                inf_28_gl[mt_i] += q_gl_i / 5.0
                raw_af_i = 0.50 * (Q_inf[mt_i] @ waf_l) + 0.25 * base_st2.sigmoid(Z_inf[mt_i] @ waf_g) + 0.25 * raw_i
                inf_28_af[mt_i] += (base_st2.sigmoid(abc_af[0] * base_st2.logit(np.clip(raw_af_i, 0.006, 0.994)) + abc_af[1] * mu8_inf[mt_i] + abc_af[2]) if is_af_t else q_gl_i) / 5.0

    register_pt("st2_27_diverse_family_simplex_ensemble", oof_27, inf_27)
    register_pt("st2_28_champion_super_ensemble_african11", oof_28_af, inf_28_af)
    register_pt("global28_champion_super_ensemble", oof_28_gl, inf_28_gl)

    oof_afr, oof_gl_d, oof_cb_d = {}, {}, {}
    for m_id, _ in GLOBAL28_MODEL_ORDER:
        if m_id in pair_acc_gl:
            oof_afr[m_id] = base_st2.compute_metrics(*(np.concatenate(pair_acc_af[m_id][j]) for j in range(3)))
            oof_gl_d[m_id] = base_st2.compute_metrics(*(np.concatenate(pair_acc_gl[m_id][j]) for j in range(3)))["log_loss_bits"]
            oof_cb_d[m_id] = base_st2.compute_metrics(*(np.concatenate(pair_acc_cb[m_id][j]) for j in range(3)))["log_loss_bits"]
        elif m_id in tr_oof:
            ll_a, jsd_a, r_a = booster.w_metrics(tr_oof[m_id][is_afr_tr], p_tr[is_afr_tr], mult_tr[is_afr_tr])
            oof_afr[m_id] = {"log_loss_bits": ll_a, "jsd": jsd_a, "pearson_r": r_a, "n_pairs": int(np.sum(mult_tr[is_afr_tr]))}
            oof_gl_d[m_id] = booster.w_metrics(tr_oof[m_id], p_tr, mult_tr)[0]
            oof_cb_d[m_id] = booster.w_metrics(tr_oof[m_id][is_cb21_tr], p_tr[is_cb21_tr], mult_tr[is_cb21_tr])[0]

    ens_weights_info = {m: round(float(w), 4) for m, w in sorted(zip(ens_ids, w_glob_acc), key=lambda x: -x[1]) if float(w) >= 0.005}
    best_cb_oof = min((m for m, _ in GLOBAL28_MODEL_ORDER), key=lambda m: oof_cb_d[m])
    base_st2.write_submission_bundle(dev_test_raw, dev_preds[best_cb_oof], base_st2.SUB_DIR / "predictions.csv", base_st2.SUB_DIR / "st2_dev_submission.zip")
    for exp_id in ("global28_champion_super_ensemble", "st2_28_champion_super_ensemble_african11", "st2_27_diverse_family_simplex_ensemble", "world8_regional_specialists", "global_deep_neural_60nets", "global_deep_extratrees", "global_deep_hist_gbdt"):
        base_st2.write_submission_bundle(dev_test_raw, dev_preds[exp_id], base_st2.SUB_DIR / exp_id / "predictions.csv", base_st2.SUB_DIR / f"{exp_id}_dev_submission.zip")

    elapsed = time.time() - t0
    base_st2.write_leaderboard_files(GLOBAL28_MODEL_ORDER, eval_preds, eval_df, oof_afr, ens_weights_info, elapsed)
    g28_rows = write_global28_report(eval_preds, eval_df, oof_gl_d, oof_cb_d, oof_afr, ens_weights_info, elapsed)
    print(f"\n{'=' * 106}\nGLOBAL-28 & CODABENCH-21 & AFRICAN-11 COMPLETE | {len(GLOBAL28_MODEL_ORDER)} Models | Winner(OOF-CB21): {best_cb_oof} | {elapsed:.1f}s\n{'=' * 106}")
    for r in g28_rows[:15]:
        vg, vc, va = r["val_global28"], r["val_codabench21"], r["val_african11"]
        print(f"{r['rank']:>2d}  {r['model_id']:<44} OOF_CB21={r['oof_codabench21_bits']:.4f}  ValGlob28={vg['log_loss_bits']:.4f}  ValCB21={vc['log_loss_bits']:.4f}  ValAfr11={va['log_loss_bits']:.4f}  r={vg['pearson_r']:.4f}")
    print(f"[Global-28 Ensemble Weights] {ens_weights_info}")


if __name__ == "__main__":
    main()
