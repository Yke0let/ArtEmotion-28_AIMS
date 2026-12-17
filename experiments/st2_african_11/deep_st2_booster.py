from __future__ import annotations

import concurrent.futures
import copy
import queue
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.optimize as opt
import torch
import torch.nn as nn
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_st2_african11 as base_st2

N_SLOTS = 8
HAS_HGB_MAX_FEAT = "max_features" in HistGradientBoostingRegressor.__init__.__code__.co_varnames
GBDT_CFGS = [
    (360, 0.025, 23, 85, 12.0, 0.50),
    (380, 0.022, 31, 110, 18.0, 0.60),
    (340, 0.028, 47, 135, 24.0, 0.55),
    (320, 0.022, 63, 165, 32.0, 0.65),
]
EXTENDED_MODEL_ORDER: list[tuple[str, str]] = [
    *base_st2.MODEL_ORDER[:19],
    ("deep_hist_gbdt", "F4+: Deep Multimodal Trees (x8 Slot-Jitter)"),
    ("deep_extratrees", "F4+: Deep Multimodal Trees (x8 Slot-Bagged)"),
    *base_st2.MODEL_ORDER[19:25],
    ("deep_neural_bagged", "F5+: Deep Multi-GPU Neural (60 Nets)"),
    base_st2.MODEL_ORDER[25],
    ("deep_regional_specialists", "F6+: Deep Regional African Specialists"),
    *base_st2.MODEL_ORDER[26:],
]


def w_metrics(q: np.ndarray, p: np.ndarray, w: np.ndarray) -> tuple[float, float, float]:
    qc = np.clip(np.asarray(q, dtype=np.float64), 0.01, 0.99)
    ws = float(np.maximum(np.sum(w), 1e-12))
    ll = float(np.sum(w * (-(p * np.log2(qc) + (1.0 - p) * np.log2(1.0 - qc)))) / ws)
    m = 0.5 * (p + qc)
    kl_p = np.where(p > 0.0, p * np.log2(np.maximum(p, 1e-12) / m), 0.0) + np.where(
        p < 1.0, (1.0 - p) * np.log2(np.maximum(1.0 - p, 1e-12) / (1.0 - m)), 0.0
    )
    jsd = float(np.sum(w * 0.5 * (kl_p + qc * np.log2(qc / m) + (1.0 - qc) * np.log2((1.0 - qc) / (1.0 - m)))) / ws)
    qm, pm = float(np.sum(w * qc) / ws), float(np.sum(w * p) / ws)
    dq, dp = qc - qm, p - pm
    r = float(np.sum(w * dq * dp) / np.sqrt((np.sum(w * dq * dq) + 1e-12) * (np.sum(w * dp * dp) + 1e-12)))
    return ll, jsd, r


def fit_simplex(
    M_mat: np.ndarray, p_true: np.ndarray, w_s: np.ndarray, w_prior: np.ndarray | None = None, is_logit: bool = False, l2_reg: float = 8e-4
) -> np.ndarray:
    K = M_mat.shape[1]
    if w_prior is None:
        indiv = np.array([w_metrics(base_st2.sigmoid(M_mat[:, j]) if is_logit else M_mat[:, j], p_true, w_s)[0] for j in range(K)])
        z0 = np.clip(-(indiv - indiv.min()) / 0.006, -30.0, 0.0)
        w_prior = np.exp(z0) / np.sum(np.exp(z0))
    if len(M_mat) < 30:
        return w_prior.copy()

    def obj(w: np.ndarray) -> float:
        q = base_st2.sigmoid(M_mat @ w) if is_logit else (M_mat @ w)
        ll, jsd, _ = w_metrics(q, p_true, w_s)
        return ll + 0.025 * jsd + l2_reg * float(np.sum((w - w_prior) ** 2))

    res = opt.minimize(
        obj, x0=w_prior.copy(), method="SLSQP", bounds=[(0.0, 1.0)] * K,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0}, options={"maxiter": 220, "ftol": 1e-9},
    )
    w_opt = np.maximum(res.x, 0.0)
    return (w_opt / np.sum(w_opt)) if np.sum(w_opt) > 0 else w_prior.copy()


def calibrate_platt_guarded(raw_q: np.ndarray, p: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    if len(raw_q) < 60:
        return 1.0, 0.0
    z = base_st2.logit(np.clip(raw_q, 0.006, 0.994))
    base_ll = w_metrics(raw_q, p, w)[0]
    res = opt.minimize(
        lambda ab: w_metrics(base_st2.sigmoid(ab[0] * z + ab[1]), p, w)[0] + 0.06 * (ab[0] - 1.0) ** 2 + 0.20 * ab[1] ** 2,
        x0=np.array([1.0, 0.0]), bounds=[(0.85, 1.20), (-0.10, 0.10)], method="L-BFGS-B",
    )
    a, b = float(res.x[0]), float(res.x[1])
    return (a, b) if w_metrics(base_st2.sigmoid(a * z + b), p, w)[0] < base_ll - 5e-5 else (1.0, 0.0)


def build_stochastic_episodes(
    train_shares: pd.DataFrame, src_counts_emp: np.ndarray, src_probs: dict[str, float], n_subsets: int = N_SLOTS, seed: int = base_st2.SEED
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows, ep_id = [], 0
    for painting, grp in train_shares.groupby("painting"):
        langs, ps, ks, ns = grp["language"].to_numpy(), grp["p"].to_numpy(), grp["k"].to_numpy(), grp["n"].to_numpy()
        m_tot = len(langs)
        if m_tot < 2:
            continue
        rw = np.array([src_probs.get(l, 0.02) for l in langs], dtype=np.float64)
        rw = 0.55 * (rw / np.maximum(rw.sum(), 1e-8)) + 0.45 / m_tot
        rw /= rw.sum()
        tgt_cnt, seen_s, max_k = np.zeros(m_tot, dtype=np.int32), set(), min(8, m_tot - 1)
        for step in range(64):
            if np.all(tgt_cnt >= n_subsets):
                break
            k = int(np.clip(rng.choice(src_counts_emp), 1, max_k)) if step % 3 != 0 else int(rng.integers(1, max_k + 1))
            s_idx = rng.choice(m_tot, size=k, replace=False, p=(rw if step % 2 == 0 else None))
            s_key = tuple(sorted(s_idx.tolist()))
            if s_key in seen_s:
                continue
            seen_s.add(s_key)
            s_mask = np.zeros(m_tot, dtype=bool)
            s_mask[s_idx] = True
            t_active = [ti for ti in np.flatnonzero(~s_mask) if tgt_cnt[ti] < n_subsets]
            if not t_active:
                continue
            ep_key = f"{painting}__ep{ep_id}"
            ep_id += 1
            for ti in t_active:
                tgt_cnt[ti] += 1
                for si in s_idx:
                    rows.append((ep_key, painting, langs[si], langs[ti], float(ps[si]), float(ks[ti]), float(ns[ti]), float(ps[ti])))
    return pd.DataFrame(rows, columns=["ep_key", "painting", "source_language", "target_language", "source_p_positive", "k_target", "n_target", "p_target"])


def concat_packs(packs: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    max_tok = max(p["src_lang_tok"].shape[1] for p in packs)
    out: dict[str, np.ndarray] = {}
    for key in packs[0]:
        if key in ("src_lang_tok", "src_feat_tok", "src_pad_mask"):
            pad_list = []
            for p in packs:
                cur = p[key]
                pw = max_tok - cur.shape[1]
                if pw > 0:
                    ps = (cur.shape[0], pw) if cur.ndim == 2 else (cur.shape[0], pw, cur.shape[2])
                    cur = np.concatenate([cur, np.full(ps, True if key == "src_pad_mask" else 0, dtype=cur.dtype)], axis=1)
                pad_list.append(cur)
            out[key] = np.concatenate(pad_list, axis=0)
        else:
            out[key] = np.concatenate([p[key] for p in packs], axis=0)
    return out


def enrich_pack_features(pack: dict[str, np.ndarray], lang_reg_ids: np.ndarray, is_afr_lang: np.ndarray) -> dict[str, np.ndarray]:
    pk = dict(pack)
    src_l, src_f, pad = pk["src_lang_tok"], pk["src_feat_tok"], pk["src_pad_mask"]
    valid = (~pad).astype(np.float32)
    corr = np.where(pad, 0.0, np.clip(src_f[:, :, 7], 0.02, 1.0))
    cw = valid * (corr ** 1.75) * np.maximum(src_f[:, :, 5], 0.3)
    cws = np.maximum(cw.sum(axis=1), 1e-6)
    cw_ps = (cw * src_f[:, :, 0]).sum(axis=1) / cws
    cw_sh = (cw * src_f[:, :, 3]).sum(axis=1) / cws
    cw_zs = (cw * src_f[:, :, 4]).sum(axis=1) / cws
    cw_std = np.sqrt(np.maximum((cw * (src_f[:, :, 3] - cw_sh[:, None]) ** 2).sum(axis=1) / cws, 0.0))
    best_s = np.argmax(np.where(pad, -9.0, src_f[:, :, 7]), axis=1)
    ri = np.arange(len(src_l))
    same_r = valid * ((lang_reg_ids[src_l] == pk["reg_id"][:, None]) & (pk["reg_id"][:, None] < 4))
    sr_cnt = same_r.sum(axis=1)
    sr_sh = np.where(sr_cnt > 0, (same_r * src_f[:, :, 3]).sum(axis=1) / np.maximum(sr_cnt, 1.0), cw_sh)
    afr_m = valid * is_afr_lang[src_l]
    af_cnt = afr_m.sum(axis=1)
    af_sh = np.where(af_cnt > 0, (afr_m * src_f[:, :, 3]).sum(axis=1) / np.maximum(af_cnt, 1.0), cw_sh)
    pi_t = pk["est_logits"][:, 1]
    q_cw = np.clip(pi_t + 0.85 * cw_sh, 0.02, 0.98)
    fam_z = pk["est_logits"][:, [2, 3, 4, 5, 8, 9, 11, 13, 14]]
    fam_p = base_st2.sigmoid(fam_z)
    p_cons = np.clip(0.35 * fam_p[:, 1] + 0.25 * q_cw + 0.25 * fam_p[:, 7] + 0.15 * fam_p[:, 5], 0.02, 0.98)
    pk["anchor_logit"] = base_st2.logit(p_cons).astype(np.float32)
    extra = np.column_stack([
        cw_ps, cw_sh, cw_zs, cw_std, q_cw, p_cons, src_f[ri, best_s, 0], src_f[ri, best_s, 3],
        np.log1p(sr_cnt), sr_sh, np.log1p(af_cnt), af_sh, fam_z.mean(axis=1), fam_z.std(axis=1), fam_p.mean(axis=1), fam_p.std(axis=1),
    ])
    pk["ms_stats"] = np.concatenate([pk["ms_stats"], np.nan_to_num(extra, nan=0.0).astype(np.float32)], axis=1)
    return pk


def build_tree_X(pk: dict[str, np.ndarray]) -> tuple[np.ndarray, int, int]:
    prob_cols = base_st2.sigmoid(pk["est_logits"][:, [2, 3, 4, 5, 8, 9, 11, 13, 14]]).astype(np.float32)
    parts = [pk["est_logits"], pk["ms_stats"], prob_cols, pk["v64"], pk["color"], pk["emo8_p"], pk["lang_oh"], pk["reg_oh"]]
    v0 = pk["est_logits"].shape[1] + pk["ms_stats"].shape[1] + prob_cols.shape[1]
    return np.concatenate(parts, axis=1), v0, v0 + pk["v64"].shape[1] + pk["color"].shape[1]


def neural_loss(logits: torch.Tensor, p_true: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    q = torch.sigmoid(logits).clamp(1e-5, 1.0 - 1e-5)
    ws = weights.sum().clamp_min(1e-8)
    ll = (weights * (-(p_true * torch.log2(q) + (1.0 - p_true) * torch.log2(1.0 - q)))).sum() / ws
    m, ps = 0.5 * (p_true + q), p_true.clamp(1e-6, 1.0 - 1e-6)
    kl_p = torch.where(p_true > 1e-6, p_true * torch.log2(ps / m), torch.zeros_like(p_true)) + torch.where(
        p_true < 1.0 - 1e-6, (1.0 - p_true) * torch.log2((1.0 - ps) / (1.0 - m)), torch.zeros_like(p_true)
    )
    jsd = (weights * 0.5 * (kl_p + q * torch.log2(q / m) + (1.0 - q) * torch.log2((1.0 - q) / (1.0 - m)))).sum() / ws
    return ll + 0.04 * jsd


def train_deep_net(
    model: nn.Module, ctx: dict[str, object], all_langs: list[str], seen_l: np.ndarray, seen_r: np.ndarray, seed_val: int
) -> tuple[np.ndarray, np.ndarray]:
    dev: torch.device = ctx["dev"]
    tr_g, inf_g = ctx["tr_g"], ctx["inf_g"]
    idx_itr, idx_iva, idx_out, p_t, w_t = ctx["itr"], ctx["iva"], ctx["out"], ctx["p"], ctx["w"]
    model = model.to(dev)
    ema = copy.deepcopy(model)
    opt_nn = torch.optim.AdamW(model.parameters(), lr=1.7e-3, weight_decay=2.8e-2)
    epochs, bs = 36, min(2048, max(256, len(idx_itr) // 16))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_nn, T_max=epochs, eta_min=6e-5)
    gen = torch.Generator(device=dev).manual_seed(seed_val)
    best_loss, best_state = float("inf"), copy.deepcopy(ema.state_dict())

    for ep in range(epochs):
        model.train()
        perm = idx_itr[torch.randperm(len(idx_itr), generator=gen, device=dev)]
        for b0 in range(0, len(perm), bs):
            bi = perm[b0 : b0 + bs]
            sub = base_st2.slice_gpu_batch(tr_g, torch.cat([bi, bi], dim=0))
            sub["x_vis"] = sub["x_vis"] + 0.035 * torch.randn(sub["x_vis"].shape, generator=gen, device=dev, dtype=sub["x_vis"].dtype)
            l1, l2 = model(sub).chunk(2, dim=0)
            wb, pb = w_t[bi], p_t[bi]
            loss = 0.5 * (neural_loss(l1, pb, wb) + neural_loss(l2, pb, wb)) + 0.30 * base_st2.rdrop_kl_bits(l1, l2, wb)
            opt_nn.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt_nn.step()
            with torch.no_grad():
                for ep_p, mp_p in zip(ema.parameters(), model.parameters()):
                    ep_p.data.mul_(0.992).add_(mp_p.data, alpha=0.008)
        sched.step()
        if (ep + 1) % 3 == 0 or ep == epochs - 1:
            base_st2.impute_unseen_embeddings(ema, seen_l, all_langs, seen_r)
            ema.eval()
            with torch.no_grad():
                vl = float(neural_loss(ema(base_st2.slice_gpu_batch(tr_g, idx_iva)), p_t[idx_iva], w_t[idx_iva]).item())
            if vl < best_loss:
                best_loss, best_state = vl, copy.deepcopy(ema.state_dict())

    ema.load_state_dict(best_state)
    base_st2.impute_unseen_embeddings(ema, seen_l, all_langs, seen_r)
    return base_st2.predict_neural_probs(ema, base_st2.slice_gpu_batch(tr_g, idx_out), bs=8192), base_st2.predict_neural_probs(ema, inf_g, bs=8192)


def main() -> None:
    t0 = time.time()
    base_st2.seed_everything(base_st2.SEED)
    base_st2.OUT_DIR.mkdir(parents=True, exist_ok=True)
    base_st2.SUB_DIR.mkdir(parents=True, exist_ok=True)

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    devices = [torch.device(f"cuda:{i}") for i in range(n_gpus)] if n_gpus > 0 else [torch.device("cpu")]
    print(f"[DeepBooster] Devices={[str(d) for d in devices]} | CPUs={base_st2.os.cpu_count()}")

    train_shares, train_shares_all, val_shares, train_emo8, tr_meta, painting_to_img, all_langs = base_st2.load_annotations()
    train_paintings_set = set(train_shares_all["painting"].unique())
    vis_cache = base_st2.load_visual_caches(painting_to_img, train_paintings_set)

    dev_test_raw = pd.read_csv("phase_inputs/dev/st2_test.csv")
    dev_test = dev_test_raw.copy()
    lang_norm = {"arabic": "Arabic", "chinese": "Chinese", "english": "English"}
    for col in ("painting", "source_language", "target_language"):
        dev_test[col] = dev_test[col].astype(str).str.strip()
        if col != "painting":
            dev_test[col] = dev_test[col].replace(lang_norm)

    all_langs = sorted(set(all_langs) | set(dev_test["source_language"].unique()) | set(dev_test["target_language"].unique()))
    n_langs = len(all_langs)
    lang_reg_ids = np.array([base_st2.REGION_TO_ID[base_st2.LANG_TO_REGION.get(l, "Other")] for l in all_langs], dtype=np.int64)
    is_afr_lang = np.array([l in base_st2.AFRICAN_SET for l in all_langs], dtype=np.float32)

    src_per_p = dev_test.groupby("painting")["source_language"].nunique().to_numpy()
    src_probs = dev_test["source_language"].value_counts(normalize=True).to_dict()
    merged_eval = dev_test.merge(
        val_shares[["painting", "language", "k", "n", "p"]], left_on=["painting", "target_language"], right_on=["painting", "language"], how="left"
    ).rename(columns={"k": "k_target", "n": "n_target", "p": "p_target"})
    valid_eval_mask = merged_eval["k_target"].notna().to_numpy()
    use_dev_slice = float(np.mean(valid_eval_mask)) > 0.50
    eval_df = merged_eval[valid_eval_mask].reset_index(drop=True) if use_dev_slice else base_st2.build_train_episodes(val_shares, src_per_p, n_repeats=2, seed=base_st2.SEED + 7)
    assert len(set(eval_df["painting"]) & train_paintings_set) == 0

    print(f"[Step 1/5] Generating x{N_SLOTS} Source-Subset Episodes & 5-Fold Painting-Disjoint BaseST2Engine...")
    tr_episodes = build_stochastic_episodes(train_shares, src_per_p, src_probs, n_subsets=N_SLOTS, seed=base_st2.SEED)
    full_engine = base_st2.BaseST2Engine(all_langs, vis_cache, devices[0]).fit(train_shares, train_shares_all, train_emo8, tr_meta, seed=base_st2.SEED)
    dev_preds, dev_pt_df, dev_pt_inv, dev_pack = full_engine.predict_all_and_extract(dev_test, group_col="painting")
    dev_pack = enrich_pack_features(dev_pack, lang_reg_ids, is_afr_lang)

    if use_dev_slice:
        eval_preds = {k: v[valid_eval_mask].copy() for k, v in dev_preds.items()}
        eval_pt_inv, inf_pack, n_dv = None, dev_pack, len(dev_pt_df)
    else:
        eval_preds, _, eval_pt_inv, eval_pack = full_engine.predict_all_and_extract(eval_df, group_col="ep_key")
        inf_pack, n_dv = concat_packs([dev_pack, enrich_pack_features(eval_pack, lang_reg_ids, is_afr_lang)]), len(dev_pt_df)

    tr_p_unique = np.array(sorted(train_shares["painting"].unique().tolist()))
    fold_pt_dfs, fold_packs, fold_base_pt = [], [], {}
    pair_keys = [m for m, _ in base_st2.MODEL_ORDER[:7]]
    fold_pair_accum: dict[str, list[list[np.ndarray]]] = {k: [[], [], []] for k in pair_keys}

    for fi, (in_idx, out_idx) in enumerate(GroupKFold(n_splits=5).split(tr_p_unique, groups=tr_p_unique)):
        in_p, out_p = set(tr_p_unique[in_idx]), set(tr_p_unique[out_idx])
        out_ep = tr_episodes[tr_episodes["painting"].isin(out_p)].reset_index(drop=True)
        eng_f = base_st2.BaseST2Engine(all_langs, vis_cache, devices[0]).fit(
            train_shares[train_shares["painting"].isin(in_p)].reset_index(drop=True),
            train_shares_all[train_shares_all["painting"].isin(in_p)].reset_index(drop=True),
            train_emo8[train_emo8["painting"].isin(in_p)].reset_index(drop=True),
            tr_meta[tr_meta["painting"].isin(in_p)].reset_index(drop=True),
            seed=base_st2.SEED + fi,
        )
        f_preds, f_pt_df, f_pt_inv, f_pack = eng_f.predict_all_and_extract(out_ep, group_col="ep_key")
        f_pt_df["fold"] = fi
        afr_ep = out_ep["target_language"].isin(base_st2.AFRICAN_SET).to_numpy()
        for pk_m in pair_keys:
            fold_pair_accum[pk_m][0].append(f_preds[pk_m][afr_ep])
            fold_pair_accum[pk_m][1].append(out_ep["k_target"].to_numpy()[afr_ep])
            fold_pair_accum[pk_m][2].append(out_ep["n_target"].to_numpy()[afr_ep])
        _, first_pos = np.unique(f_pt_inv, return_index=True)
        for m_name, arr in f_preds.items():
            fold_base_pt.setdefault(m_name, []).append(arr[first_pos])
        fold_pt_dfs.append(f_pt_df)
        fold_packs.append(enrich_pack_features(f_pack, lang_reg_ids, is_afr_lang))

    tr_pt_df = pd.concat(fold_pt_dfs, ignore_index=True)
    tr_pack = concat_packs(fold_packs)
    grp_pt = tr_pt_df.groupby(["painting", "target_language"], sort=False)
    pt_rank = grp_pt.cumcount().to_numpy()
    pt_cnt = grp_pt["t_id"].transform("count").to_numpy()
    tr_oof: dict[str, np.ndarray] = {k: np.concatenate(v, axis=0) for k, v in fold_base_pt.items()}
    n_tr_tot, n_inf_tot = len(tr_pt_df), len(inf_pack["t_id"])
    print(f"[DataReady] Train OOF rows={n_tr_tot:,} | Inference rows={n_inf_tot:,}")

    def register_pt(m_id: str, oof_pt: np.ndarray, inf_pt: np.ndarray) -> None:
        oof_c, inf_c = np.clip(oof_pt, 0.012, 0.988), np.clip(inf_pt, 0.012, 0.988)
        tr_oof[m_id] = oof_c
        dev_preds[m_id] = inf_c[:n_dv][dev_pt_inv]
        eval_preds[m_id] = dev_preds[m_id][valid_eval_mask].copy() if use_dev_slice else inf_c[n_dv:][eval_pt_inv]

    print("[Step 2/5] Training Multimodal Ridge & Deep Slot-Bagged / Visual-Jittered Trees...")
    X_tr_tree, v_c0, v_c1 = build_tree_X(tr_pack)
    X_inf_tree, _, _ = build_tree_X(inf_pack)
    k_tr, n_tr, p_tr = tr_pt_df["k_target"].to_numpy(float), tr_pt_df["n_target"].to_numpy(float), tr_pt_df["p_target"].to_numpy(float)
    mult_tr, folds_tr, reg_id_tr = tr_pt_df["mult"].to_numpy(float), tr_pt_df["fold"].to_numpy(), tr_pack["reg_id"]
    is_afr_tr = tr_pt_df["target_language"].isin(base_st2.AFRICAN_SET).to_numpy()
    tr_paintings_col = tr_pt_df["painting"].to_numpy()

    w_fit = mult_tr * (n_tr / (n_tr + 4.0)) * np.where(is_afr_tr, 2.6, 0.65)
    w_ep_eval = (mult_tr / np.maximum(pt_cnt, 1.0)) * np.where(is_afr_tr, 2.5, 0.65)
    y_tr_lo = base_st2.logit((k_tr + 1.2 * tr_pack["est_logits"][:, 1]) / (n_tr + 1.2))
    p_tr_sm = (k_tr + 0.35 * tr_pack["est_logits"][:, 1]) / (n_tr + 0.35)

    oof_17, inf_17 = np.zeros(n_tr_tot), np.zeros(n_inf_tot)
    oof_18, inf_18 = np.zeros(n_tr_tot), np.zeros(n_inf_tot)
    oof_19, inf_19 = np.zeros(n_tr_tot), np.zeros(n_inf_tot)
    oof_dgb, inf_dgb = np.zeros(n_tr_tot), np.zeros(n_inf_tot)
    oof_det, inf_det = np.zeros(n_tr_tot), np.zeros(n_inf_tot)

    for fi in range(5):
        m_in, m_out = folds_tr != fi, folds_tr == fi
        sc_r = StandardScaler().fit(X_tr_tree[m_in])
        X_in_s, X_out_s, X_inf_s = sc_r.transform(X_tr_tree[m_in]), sc_r.transform(X_tr_tree[m_out]), sc_r.transform(X_inf_tree)
        r_lo = RidgeCV(alphas=np.logspace(1.5, 4.8, 12)).fit(X_in_s, y_tr_lo[m_in], sample_weight=w_fit[m_in])
        r_pr = RidgeCV(alphas=np.logspace(1.5, 4.8, 12)).fit(X_in_s, p_tr[m_in], sample_weight=w_fit[m_in])
        oof_17[m_out] = 0.55 * base_st2.sigmoid(r_lo.predict(X_out_s)) + 0.45 * np.clip(r_pr.predict(X_out_s), 0.015, 0.985)
        inf_17 += (0.55 * base_st2.sigmoid(r_lo.predict(X_inf_s)) + 0.45 * np.clip(r_pr.predict(X_inf_s), 0.015, 0.985)) / 5.0

        rng_j = np.random.default_rng(base_st2.SEED + 50 + fi)
        X_in_jit = X_tr_tree[m_in].copy()
        vis_std = np.std(X_in_jit[:, v_c0:v_c1], axis=0, keepdims=True) + 1e-6
        X_in_jit[:, v_c0:v_c1] += rng_j.normal(0.0, 0.035, size=(int(np.sum(m_in)), v_c1 - v_c0)).astype(np.float32) * vis_std

        gb0 = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.03, max_leaf_nodes=31, min_samples_leaf=95, l2_regularization=12.0, random_state=base_st2.SEED + fi).fit(X_in_jit, p_tr[m_in], sample_weight=w_fit[m_in])
        oof_18[m_out], inf_18 = np.clip(gb0.predict(X_tr_tree[m_out]), 0.015, 0.985), inf_18 + np.clip(gb0.predict(X_inf_tree), 0.015, 0.985) / 5.0

        m_s01 = m_in & (pt_rank < 2)
        et0 = ExtraTreesRegressor(n_estimators=360, max_depth=15, min_samples_leaf=15, max_features=0.45, n_jobs=-1, random_state=base_st2.SEED + 10 + fi).fit(X_tr_tree[m_s01], p_tr[m_s01], sample_weight=w_fit[m_s01])
        oof_19[m_out], inf_19 = np.clip(et0.predict(X_tr_tree[m_out]), 0.015, 0.985), inf_19 + np.clip(et0.predict(X_inf_tree), 0.015, 0.985) / 5.0

        gb_o, gb_i = np.zeros(int(np.sum(m_out))), np.zeros(n_inf_tot)
        for ci, (nit, lr_g, mln, msl, l2g, mfeat) in enumerate(GBDT_CFGS):
            kw = {"max_features": mfeat} if HAS_HGB_MAX_FEAT else {}
            y_use = p_tr[m_in] if ci % 2 == 0 else p_tr_sm[m_in]
            gbi = HistGradientBoostingRegressor(max_iter=nit, learning_rate=lr_g, max_leaf_nodes=mln, min_samples_leaf=msl, l2_regularization=l2g, random_state=base_st2.SEED + 100 * fi + ci, **kw).fit(X_in_jit, y_use, sample_weight=w_fit[m_in])
            gb_o += np.clip(gbi.predict(X_tr_tree[m_out]), 0.015, 0.985) / 6.0
            gb_i += np.clip(gbi.predict(X_inf_tree), 0.015, 0.985) / 6.0
        for half in (0, 1):
            mh = m_in & ((pt_rank % 2) == half)
            kw = {"max_features": 0.55} if HAS_HGB_MAX_FEAT else {}
            gbh = HistGradientBoostingRegressor(max_iter=340, learning_rate=0.025, max_leaf_nodes=31, min_samples_leaf=45, l2_regularization=10.0, random_state=base_st2.SEED + 200 + 10 * fi + half, **kw).fit(X_tr_tree[mh], p_tr[mh], sample_weight=w_fit[mh])
            gb_o += np.clip(gbh.predict(X_tr_tree[m_out]), 0.015, 0.985) / 6.0
            gb_i += np.clip(gbh.predict(X_inf_tree), 0.015, 0.985) / 6.0
        oof_dgb[m_out], inf_dgb = gb_o, inf_dgb + gb_i / 5.0

        et_o, et_i, n_ens_t = np.zeros(int(np.sum(m_out))), np.zeros(n_inf_tot), 0.0
        for s in range(N_SLOTS):
            ms = m_in & (pt_rank == (s % pt_cnt))
            ets = ExtraTreesRegressor(n_estimators=160, max_depth=16, min_samples_leaf=10 + (s % 3) * 4, max_features=0.35 + 0.06 * (s % 3), n_jobs=-1, random_state=base_st2.SEED + 300 + 20 * fi + s).fit(X_tr_tree[ms], p_tr[ms], sample_weight=w_fit[ms])
            et_o += np.clip(ets.predict(X_tr_tree[m_out]), 0.015, 0.985)
            et_i += np.clip(ets.predict(X_inf_tree), 0.015, 0.985)
            n_ens_t += 1.0
            if s < 4:
                rfs = RandomForestRegressor(n_estimators=110, max_depth=14, min_samples_leaf=14, max_features=0.35, max_samples=0.75, n_jobs=-1, random_state=base_st2.SEED + 500 + 20 * fi + s).fit(X_tr_tree[ms], p_tr[ms], sample_weight=w_fit[ms])
                et_o += 0.75 * np.clip(rfs.predict(X_tr_tree[m_out]), 0.015, 0.985)
                et_i += 0.75 * np.clip(rfs.predict(X_inf_tree), 0.015, 0.985)
                n_ens_t += 0.75
        oof_det[m_out], inf_det = et_o / n_ens_t, inf_det + (et_i / n_ens_t) / 5.0

    register_pt("st2_17_multimodal_ridge_logodds", oof_17, inf_17)
    register_pt("st2_18_hist_gbdt_multimodal", oof_18, inf_18)
    register_pt("st2_19_random_forest_extratrees_multimodal", oof_19, inf_19)
    register_pt("deep_hist_gbdt", oof_dgb, inf_dgb)
    register_pt("deep_extratrees", oof_det, inf_det)

    print(f"[Step 3/5] Training 60 Deep Multimodal Neural Networks across {len(devices)} device(s)...")
    x_src_tr = np.concatenate([tr_pack["est_logits"], tr_pack["ms_stats"]], axis=1)
    x_vis_tr = np.concatenate([tr_pack["v64"], tr_pack["color"], tr_pack["emo8_p"], tr_pack["est_logits"][:, 10:18]], axis=1)
    d_src, d_vis = x_src_tr.shape[1], x_vis_tr.shape[1]
    nn_oof = [np.zeros(n_tr_tot) for _ in range(4)]
    nn_inf = [np.zeros(n_inf_tot) for _ in range(4)]

    for fi in range(5):
        m_in, m_out = folds_tr != fi, folds_tr == fi
        in_p_arr = np.unique(tr_paintings_col[m_in])
        np.random.default_rng(base_st2.SEED + 700 + fi).shuffle(in_p_arr)
        val_set = set(in_p_arr[: max(1, int(0.14 * len(in_p_arr)))].tolist())
        is_iva = m_in & np.isin(tr_paintings_col, list(val_set))
        is_itr = m_in & (~is_iva)
        seen_l = np.bincount(tr_pack["t_id"][is_itr], minlength=n_langs) >= 10
        seen_r = np.bincount(tr_pack["reg_id"][is_itr], minlength=5) >= 10
        sc_d = {"src": StandardScaler().fit(x_src_tr[m_in]), "vis": StandardScaler().fit(x_vis_tr[m_in])}

        ctxs = {}
        for d in devices:
            ctxs[d] = {
                "dev": d, "tr_g": base_st2.pack_to_gpu_tensors(tr_pack, sc_d, d), "inf_g": base_st2.pack_to_gpu_tensors(inf_pack, sc_d, d),
                "itr": torch.tensor(np.flatnonzero(is_itr), dtype=torch.long, device=d),
                "iva": torch.tensor(np.flatnonzero(is_iva), dtype=torch.long, device=d),
                "out": torch.tensor(np.flatnonzero(m_out), dtype=torch.long, device=d),
                "p": torch.tensor(p_tr, dtype=torch.float32, device=d), "w": torch.tensor(w_fit, dtype=torch.float32, device=d),
            }
        job_q: queue.Queue[tuple[int, nn.Module, int]] = queue.Queue()
        for si in range(3):
            builders = [
                lambda: base_st2.ResidualMLPNet(d_src + d_vis, n_langs),
                lambda: base_st2.GatedMultimodalGMUNet(d_src, d_vis, n_langs),
                lambda: base_st2.FiLMCulturalColorNet(d_src, d_vis, n_langs),
                lambda: base_st2.SetTransformerCrossAttnGMUNet(d_vis, d_src, n_langs),
            ]
            for ai, b_fn in enumerate(builders):
                sv = base_st2.SEED + 1000 + 100 * fi + 20 * si + ai
                base_st2.seed_everything(sv)
                job_q.put((ai, b_fn(), sv))

        def gpu_worker(dev_w: torch.device) -> list[tuple[int, np.ndarray, np.ndarray]]:
            res_w = []
            while True:
                try:
                    ai_w, mod_w, sv_w = job_q.get_nowait()
                except queue.Empty:
                    break
                if dev_w.type == "cuda":
                    with torch.cuda.device(dev_w):
                        po, pi = train_deep_net(mod_w, ctxs[dev_w], all_langs, seen_l, seen_r, sv_w)
                else:
                    po, pi = train_deep_net(mod_w, ctxs[dev_w], all_langs, seen_l, seen_r, sv_w)
                res_w.append((ai_w, po, pi))
            return res_w

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as ex:
            for worker_out in ex.map(gpu_worker, devices):
                for ai_w, po, pi in worker_out:
                    nn_oof[ai_w][m_out] += po / 3.0
                    nn_inf[ai_w] += pi / 15.0

    for ai, m_id in enumerate(("st2_22_neural_residual_mlp_rdrop", "st2_23_neural_gated_multimodal_gmu", "st2_24_neural_film_cultural_color_net", "st2_25_neural_set_transformer_cross_attn")):
        register_pt(m_id, nn_oof[ai], nn_inf[ai])

    Q_nn_tr, Q_nn_inf = np.column_stack(nn_oof), np.column_stack(nn_inf)
    oof_dnn, inf_dnn = np.zeros(n_tr_tot), np.zeros(n_inf_tot)
    for fi in range(5):
        m_in, m_out = folds_tr != fi, folds_tr == fi
        w_nn = fit_simplex(Q_nn_tr[m_in & is_afr_tr], p_tr[m_in & is_afr_tr], w_ep_eval[m_in & is_afr_tr], l2_reg=2e-3)
        oof_dnn[m_out] = 0.65 * (Q_nn_tr[m_out] @ w_nn) + 0.35 * base_st2.sigmoid(base_st2.logit(Q_nn_tr[m_out]) @ w_nn)
        inf_dnn += (0.65 * (Q_nn_inf @ w_nn) + 0.35 * base_st2.sigmoid(base_st2.logit(Q_nn_inf) @ w_nn)) / 5.0
    register_pt("deep_neural_bagged", oof_dnn, inf_dnn)

    print("[Step 4/5] Training Regional African Specialists (st2_26 & deep_regional_specialists)...")
    base_meta_keys = ["st2_09_multisource_annotator_n_weighted", "st2_11_gaussian_process_ledoit_wolf_mvn", "st2_13_collaborative_painting_knn", "st2_15_vision_only_3large_svd_ridge", "st2_17_multimodal_ridge_logodds", "st2_20_hierarchical_8emotions_kl_bridge", "deep_hist_gbdt", "deep_extratrees", "deep_neural_bagged"]
    inf_base_cols = []
    for mk in base_meta_keys:
        c_dv = dev_preds[mk][np.unique(dev_pt_inv, return_index=True)[1]]
        c_ev = np.empty(0) if use_dev_slice else eval_preds[mk][np.unique(eval_pt_inv, return_index=True)[1]]
        inf_base_cols.append(np.concatenate([c_dv, c_ev]))
    P_meta_tr = np.column_stack([tr_oof[mk] for mk in base_meta_keys])
    P_meta_inf = np.column_stack(inf_base_cols)
    X_sp_tr = np.column_stack([P_meta_tr, base_st2.logit(P_meta_tr), tr_pack["est_logits"], tr_pack["ms_stats"][:, :18], tr_pack["emo8_p"], tr_pack["lang_oh"]])
    X_sp_inf = np.column_stack([P_meta_inf, base_st2.logit(P_meta_inf), inf_pack["est_logits"], inf_pack["ms_stats"][:, :18], inf_pack["emo8_p"], inf_pack["lang_oh"]])

    oof_26, inf_26 = np.zeros(n_tr_tot), np.zeros(n_inf_tot)
    oof_dsp, inf_dsp = np.zeros(n_tr_tot), np.zeros(n_inf_tot)
    anchor_tr = 0.45 * oof_det + 0.35 * oof_dgb + 0.20 * oof_dnn
    anchor_inf = 0.45 * inf_det + 0.35 * inf_dgb + 0.20 * inf_dnn

    for fi in range(5):
        m_in, m_out = folds_tr != fi, folds_tr == fi
        sc_s = StandardScaler().fit(X_sp_tr[m_in])
        Xs_in, Xs_inf = sc_s.transform(X_sp_tr[m_in]), sc_s.transform(X_sp_inf)
        for r_idx in range(5):
            rb = np.where(reg_id_tr[m_in] == r_idx, 5.0, np.where(is_afr_tr[m_in], 0.55, 0.18)) if r_idx < 4 else np.where(reg_id_tr[m_in] == 4, 4.0, 0.25)
            w_sp = w_fit[m_in] * rb
            rr = RidgeCV(alphas=np.logspace(2.0, 5.0, 10)).fit(Xs_in, p_tr[m_in], sample_weight=w_sp)
            rg = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.025, max_leaf_nodes=15, min_samples_leaf=90, l2_regularization=20.0, random_state=base_st2.SEED + 800 + 10 * fi + r_idx).fit(Xs_in, p_tr[m_in], sample_weight=w_sp)
            m_s0 = m_in & (pt_rank == 0)
            w_sp0 = w_fit[m_s0] * (np.where(reg_id_tr[m_s0] == r_idx, 5.0, 0.45) if r_idx < 4 else np.where(reg_id_tr[m_s0] == 4, 4.0, 0.25))
            ret = ExtraTreesRegressor(n_estimators=220, max_depth=10, min_samples_leaf=16, max_features=0.45, n_jobs=-1, random_state=base_st2.SEED + 900 + 10 * fi + r_idx).fit(sc_s.transform(X_sp_tr[m_s0]), p_tr[m_s0], sample_weight=w_sp0)

            n_r_uniq = int(len(np.unique(tr_paintings_col[m_in & (reg_id_tr == r_idx)])))
            lam = n_r_uniq / (n_r_uniq + 90.0)
            ro_m, ri_m = m_out & (reg_id_tr == r_idx), inf_pack["reg_id"] == r_idx
            if np.any(ro_m):
                Xo = sc_s.transform(X_sp_tr[ro_m])
                p26 = 0.50 * np.clip(rr.predict(Xo), 0.015, 0.985) + 0.50 * np.clip(rg.predict(Xo), 0.015, 0.985)
                pdsp = 0.30 * np.clip(rr.predict(Xo), 0.015, 0.985) + 0.35 * np.clip(rg.predict(Xo), 0.015, 0.985) + 0.35 * np.clip(ret.predict(Xo), 0.015, 0.985)
                oof_26[ro_m] = 0.45 * anchor_tr[ro_m] + 0.55 * p26
                oof_dsp[ro_m] = (1.0 - 0.65 * lam) * anchor_tr[ro_m] + (0.65 * lam) * pdsp
            if np.any(ri_m):
                Xi = Xs_inf[ri_m]
                p26_i = 0.50 * np.clip(rr.predict(Xi), 0.015, 0.985) + 0.50 * np.clip(rg.predict(Xi), 0.015, 0.985)
                pdsp_i = 0.30 * np.clip(rr.predict(Xi), 0.015, 0.985) + 0.35 * np.clip(rg.predict(Xi), 0.015, 0.985) + 0.35 * np.clip(ret.predict(Xi), 0.015, 0.985)
                inf_26[ri_m] += (0.45 * anchor_inf[ri_m] + 0.55 * p26_i) / 5.0
                inf_dsp[ri_m] += ((1.0 - 0.65 * lam) * anchor_inf[ri_m] + (0.65 * lam) * pdsp_i) / 5.0

    register_pt("st2_26_regional_african_specialists_4regions", oof_26, inf_26)
    register_pt("deep_regional_specialists", oof_dsp, inf_dsp)

    print("[Step 5/5] Fitting Nested-OOF Simplex (st2_27) & Champion Hybrid Super-Ensemble (st2_28)...")
    ens_ids = [
        "st2_09_multisource_annotator_n_weighted", "st2_11_gaussian_process_ledoit_wolf_mvn", "st2_13_collaborative_painting_knn",
        "st2_15_vision_only_3large_svd_ridge", "st2_17_multimodal_ridge_logodds", "st2_18_hist_gbdt_multimodal",
        "st2_19_random_forest_extratrees_multimodal", "deep_hist_gbdt", "deep_extratrees", "st2_20_hierarchical_8emotions_kl_bridge",
        "st2_21_stilts_art_style_genre_bridge", "st2_22_neural_residual_mlp_rdrop", "st2_23_neural_gated_multimodal_gmu",
        "st2_24_neural_film_cultural_color_net", "st2_25_neural_set_transformer_cross_attn", "deep_neural_bagged",
        "st2_26_regional_african_specialists_4regions", "deep_regional_specialists",
    ]
    _, dv_u_idx = np.unique(dev_pt_inv, return_index=True)
    Q_tr = np.column_stack([tr_oof[m] for m in ens_ids])
    Q_dv = np.column_stack([dev_preds[m][dv_u_idx] for m in ens_ids])
    Q_inf = Q_dv if use_dev_slice else np.vstack([Q_dv, np.column_stack([eval_preds[m][np.unique(eval_pt_inv, return_index=True)[1]] for m in ens_ids])])
    Z_tr, Z_inf = base_st2.logit(np.clip(Q_tr, 0.008, 0.992)), base_st2.logit(np.clip(Q_inf, 0.008, 0.992))
    inf_is_afr = inf_pack["reg_id"] < 4

    w_afr_acc = np.zeros(len(ens_ids))
    oof_27, inf_27 = np.zeros(n_tr_tot), np.zeros(n_inf_tot)
    oof_28, inf_28 = np.zeros(n_tr_tot), np.zeros(n_inf_tot)

    for fi in range(5):
        m_in, m_out = folds_tr != fi, folds_tr == fi
        f_af, f_ot = m_in & is_afr_tr, m_in & (~is_afr_tr)
        w_af = fit_simplex(Q_tr[f_af], p_tr[f_af], w_ep_eval[f_af], l2_reg=6e-4)
        w_ot = fit_simplex(Q_tr[f_ot], p_tr[f_ot], w_ep_eval[f_ot], l2_reg=6e-4)
        w_afr_acc += w_af / 5.0

        oof_27[m_out] = np.where(is_afr_tr[m_out], Q_tr[m_out] @ w_af, Q_tr[m_out] @ w_ot)
        inf_27 += np.where(inf_is_afr, Q_inf @ w_af, Q_inf @ w_ot) / 5.0

        wg_af = fit_simplex(Z_tr[f_af], p_tr[f_af], w_ep_eval[f_af], w_prior=w_af, is_logit=True, l2_reg=8e-4)
        wg_ot = fit_simplex(Z_tr[f_ot], p_tr[f_ot], w_ep_eval[f_ot], w_prior=w_ot, is_logit=True, l2_reg=8e-4)

        nest_q = np.zeros(n_tr_tot)
        for fj in [f for f in range(5) if f != fi]:
            ni, no = m_in & (folds_tr != fj), m_in & (folds_tr == fj)
            wna = fit_simplex(Q_tr[ni & is_afr_tr], p_tr[ni & is_afr_tr], w_ep_eval[ni & is_afr_tr], l2_reg=6e-4)
            wgna = fit_simplex(Z_tr[ni & is_afr_tr], p_tr[ni & is_afr_tr], w_ep_eval[ni & is_afr_tr], w_prior=wna, is_logit=True, l2_reg=8e-4)
            wno = fit_simplex(Q_tr[ni & (~is_afr_tr)], p_tr[ni & (~is_afr_tr)], w_ep_eval[ni & (~is_afr_tr)], l2_reg=6e-4)
            for r_idx in range(5):
                rm = no & (reg_id_tr == r_idx)
                if not np.any(rm):
                    continue
                if r_idx < 4:
                    ri = ni & (reg_id_tr == r_idx)
                    w_r = fit_simplex(Q_tr[ri], p_tr[ri], w_ep_eval[ri], w_prior=wna, l2_reg=0.04) if int(np.sum(ri)) >= 120 else wna
                    nest_q[rm] = 0.55 * (Q_tr[rm] @ wna) + 0.25 * base_st2.sigmoid(Z_tr[rm] @ wgna) + 0.20 * (Q_tr[rm] @ w_r)
                else:
                    nest_q[rm] = 0.75 * (Q_tr[rm] @ wno) + 0.25 * base_st2.sigmoid(Z_tr[rm] @ wno)

        a_af, b_af = calibrate_platt_guarded(nest_q[f_af], p_tr[f_af], w_ep_eval[f_af])
        a_ot, b_ot = calibrate_platt_guarded(nest_q[f_ot], p_tr[f_ot], w_ep_eval[f_ot])

        for r_idx in range(5):
            ro_m, ri_m = m_out & (reg_id_tr == r_idx), inf_pack["reg_id"] == r_idx
            if r_idx < 4:
                ri_tr = m_in & (reg_id_tr == r_idx)
                w_r = fit_simplex(Q_tr[ri_tr], p_tr[ri_tr], w_ep_eval[ri_tr], w_prior=w_af, l2_reg=0.04) if int(np.sum(ri_tr)) >= 120 else w_af
                if np.any(ro_m):
                    raw_o = 0.55 * (Q_tr[ro_m] @ w_af) + 0.25 * base_st2.sigmoid(Z_tr[ro_m] @ wg_af) + 0.20 * (Q_tr[ro_m] @ w_r)
                    oof_28[ro_m] = base_st2.sigmoid(a_af * base_st2.logit(raw_o) + b_af)
                if np.any(ri_m):
                    raw_i = 0.55 * (Q_inf[ri_m] @ w_af) + 0.25 * base_st2.sigmoid(Z_inf[ri_m] @ wg_af) + 0.20 * (Q_inf[ri_m] @ w_r)
                    inf_28[ri_m] += base_st2.sigmoid(a_af * base_st2.logit(raw_i) + b_af) / 5.0
            else:
                if np.any(ro_m):
                    raw_o = 0.75 * (Q_tr[ro_m] @ w_ot) + 0.25 * base_st2.sigmoid(Z_tr[ro_m] @ wg_ot)
                    oof_28[ro_m] = base_st2.sigmoid(a_ot * base_st2.logit(raw_o) + b_ot)
                if np.any(ri_m):
                    raw_i = 0.75 * (Q_inf[ri_m] @ w_ot) + 0.25 * base_st2.sigmoid(Z_inf[ri_m] @ wg_ot)
                    inf_28[ri_m] += base_st2.sigmoid(a_ot * base_st2.logit(raw_i) + b_ot) / 5.0

    register_pt("st2_27_diverse_family_simplex_ensemble", oof_27, inf_27)
    register_pt("st2_28_champion_super_ensemble_african11", oof_28, inf_28)

    tr_oof_afr_metrics: dict[str, dict[str, float]] = {}
    p_afr_tr, w_afr_pair = p_tr[is_afr_tr], mult_tr[is_afr_tr]
    for m_id, _ in EXTENDED_MODEL_ORDER:
        if m_id in fold_pair_accum:
            tr_oof_afr_metrics[m_id] = base_st2.compute_metrics(*(np.concatenate(fold_pair_accum[m_id][j]) for j in range(3)))
        elif m_id in tr_oof:
            ll_m, jsd_m, r_m = w_metrics(tr_oof[m_id][is_afr_tr], p_afr_tr, w_afr_pair)
            tr_oof_afr_metrics[m_id] = {"log_loss_bits": ll_m, "jsd": jsd_m, "pearson_r": r_m, "n_pairs": int(np.sum(w_afr_pair))}

    ens_weights_info = {m: round(float(w), 4) for m, w in sorted(zip(ens_ids, w_afr_acc), key=lambda x: -x[1]) if float(w) >= 0.005}
    best_oof_id = min((m for m, _ in EXTENDED_MODEL_ORDER), key=lambda m: tr_oof_afr_metrics[m]["log_loss_bits"])
    base_st2.write_submission_bundle(dev_test_raw, dev_preds[best_oof_id], base_st2.SUB_DIR / "predictions.csv", base_st2.SUB_DIR / "st2_dev_submission.zip")
    for exp_id in ("st2_28_champion_super_ensemble_african11", "st2_27_diverse_family_simplex_ensemble", "deep_regional_specialists", "deep_neural_bagged", "deep_extratrees", "deep_hist_gbdt"):
        base_st2.write_submission_bundle(dev_test_raw, dev_preds[exp_id], base_st2.SUB_DIR / exp_id / "predictions.csv", base_st2.SUB_DIR / f"{exp_id}_dev_submission.zip")

    elapsed = time.time() - t0
    payload = base_st2.write_leaderboard_files(EXTENDED_MODEL_ORDER, eval_preds, eval_df, tr_oof_afr_metrics, ens_weights_info, elapsed)
    print(f"\n{'=' * 98}\nDEEP ST2 AFRICAN-11 BOOSTER COMPLETE | 32 Models | OOF Winner: {best_oof_id} | {elapsed:.1f}s\n{'=' * 98}")
    for rec in payload["leaderboard"][:14]:
        ov = rec["overall_african_11"]
        tb = tr_oof_afr_metrics[rec["model_id"]]["log_loss_bits"]
        print(f"{rec['rank']:>3d}  {rec['model_id']:<46} OOF={tb:.4f}  ValBits={ov['log_loss_bits']:.4f}  JSD={ov['jsd']:.4f}  r={ov['pearson_r']:.4f}")
    print(f"[Ensemble Top Weights] {ens_weights_info}")


if __name__ == "__main__":
    main()
