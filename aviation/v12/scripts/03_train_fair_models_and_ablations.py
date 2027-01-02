"""Step 3 (V12): Core Neural Architectures, Pruned Potential Cubic Prior, and Feature Builders.

All paths strictly relative via config.py.
Key V12 upgrades:
1. Wind-free fixed-air-distance single-Mach state tensor (6 channels: h, T, gradT, m_rem(M), M, L),
   guaranteeing exact 0.000 g wind invariance by construction for air-distance missions.
2. Pruned single-Mach cubic potential prior retaining ONLY the 21 Mach-coupled monomials
   (eliminating 34 identically-zero Mach-independent columns in B(M2) - B(M1) that cause
   rank deficiency), with explicit rank and condition-number diagnostics.
"""
from itertools import combinations_with_replacement
import numpy as np
import pandas as pd
import torch
from torch import nn

import config as cfg


def route_bootstrap_ci(vals, routes, seed=871, n_boot=3000):
    g = pd.DataFrame({"v": vals, "r": routes}).groupby("r")["v"].agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    s = g[idx].sum(axis=1)
    m = s[:, 0] / s[:, 1]
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def build_cubic_features(A):
    cols = [np.ones((len(A), 1), dtype=np.float64)]
    D = A.shape[1]
    for deg in (1, 2, 3):
        for comb in combinations_with_replacement(range(D), deg):
            cols.append(np.prod(A[:, comb], axis=1, keepdims=True))
    return np.hstack(cols)


def build_mach_coupled_cubic_features(S_std, mach_col_idx=3):
    """Build ONLY the Mach-coupled degree-3 monomials (21 active terms for D=5).

    In a 5-variable degree-3 polynomial over [h, T, m_entry, M, L], 34 monomials do not
    contain M and cancel identically in B(z, M2) - B(z, M1). Retaining only the 21 monomials
    containing at least one factor of M yields a full-rank, well-conditioned difference basis
    and makes explicit that difference supervision identifies Phi(z, M) up to an additive
    Mach-independent gauge function C(z).
    """
    D = S_std.shape[1]
    cols = []
    names = []
    var_names = ["h", "T", "m", "M", "L"]
    for deg in (1, 2, 3):
        for comb in combinations_with_replacement(range(D), deg):
            if mach_col_idx in comb:
                cols.append(np.prod(S_std[:, comb], axis=1, keepdims=True))
                names.append("*".join(var_names[c] for c in comb))
    return np.hstack(cols), names


def fit_pruned_potential_cubic(h_seq, T_seq, m_entry, M1, M2, L_km, Y_spec, tr_idx, ridge=1e-8):
    """Fit pruned 21-term Mach-coupled cubic potential prior and return design-matrix audit."""
    def single_static(M_s):
        return np.column_stack([
            h_seq.mean(axis=1), T_seq.mean(axis=1), m_entry, M_s, L_km
        ]).astype(np.float64)

    S1 = single_static(M1)
    S2 = single_static(M2)
    S_tr = np.vstack([S1[tr_idx], S2[tr_idx]])
    mu_s = S_tr.mean(axis=0)
    sd_s = np.maximum(S_tr.std(axis=0), 1e-8)

    # Audit unpruned 55-term basis vs pruned 21-term basis
    B1_raw = build_cubic_features((S1 - mu_s) / sd_s)[:, 1:]
    B2_raw = build_cubic_features((S2 - mu_s) / sd_s)[:, 1:]
    dB_raw = B2_raw - B1_raw
    raw_zero_cols = int((np.abs(dB_raw[tr_idx]).max(axis=0) == 0.0).sum())
    raw_rank = int(np.linalg.matrix_rank(dB_raw[tr_idx]))

    B1_act, term_names = build_mach_coupled_cubic_features((S1 - mu_s) / sd_s, mach_col_idx=3)
    B2_act, _ = build_mach_coupled_cubic_features((S2 - mu_s) / sd_s, mach_col_idx=3)
    dB_act = B2_act - B1_act
    act_rank = int(np.linalg.matrix_rank(dB_act[tr_idx]))
    cond_act = float(np.linalg.cond(dB_act[tr_idx]))

    BtB = dB_act[tr_idx].T @ dB_act[tr_idx] + ridge * np.eye(dB_act.shape[1])
    beta_act = np.linalg.solve(BtB, dB_act[tr_idx].T @ Y_spec[tr_idx])
    pred_spec = (dB_act @ beta_act).astype(np.float64)

    # Verify exact numerical equivalence with unpruned ridge solution
    beta_raw = np.linalg.solve(dB_raw[tr_idx].T @ dB_raw[tr_idx] + ridge * np.eye(dB_raw.shape[1]),
                               dB_raw[tr_idx].T @ Y_spec[tr_idx])
    max_equiv_diff = float(np.abs((dB_raw @ beta_raw) - pred_spec).max())

    audit = {
        "unpruned_cols": int(dB_raw.shape[1]),
        "unpruned_identically_zero_cols": raw_zero_cols,
        "unpruned_rank": raw_rank,
        "pruned_active_mach_cols": int(dB_act.shape[1]),
        "pruned_rank": act_rank,
        "pruned_full_rank": bool(act_rank == dB_act.shape[1]),
        "pruned_condition_number": cond_act,
        "ridge_lambda": ridge,
        "max_spec_diff_vs_unpruned": max_equiv_diff,
        "active_terms": term_names,
    }
    params = dict(mu_s=mu_s, sd_s=sd_s, beta=beta_act)
    return pred_spec, params, audit


def predict_pruned_potential_cubic(h_seq, T_seq, m_entry, M1, M2, L_km, params):
    def single_static(M_s):
        return np.column_stack([
            h_seq.mean(axis=1), T_seq.mean(axis=1), m_entry, M_s, L_km
        ]).astype(np.float64)
    B1, _ = build_mach_coupled_cubic_features((single_static(M1) - params["mu_s"]) / params["sd_s"], mach_col_idx=3)
    B2, _ = build_mach_coupled_cubic_features((single_static(M2) - params["mu_s"]) / params["sd_s"], mach_col_idx=3)
    return ((B2 - B1) @ params["beta"]).astype(np.float64)


def build_single_mach_tensor_nowind(h_seq, T_seq, m_entry, M_single, L_km, M_for_mass=None):
    """Build (N, T, 6) WIND-FREE single-Mach state tensor for fixed-air-distance missions:
      [h_t, T_t, grad_T_t, m_rem(t; M_mass), M_single, L_km]

    Excluding horizontal wind W_t structurally guarantees exact 0.000 g wind invariance for
    fixed-air-distance cruise comparisons. (For ground-distance missions, wind enters air
    distance L_air = L_gnd * V_TAS / V_GS upstream of this encoder.)
    """
    N, T = h_seq.shape
    ds_km = L_km[:, None] / T
    grad_T = np.zeros_like(T_seq, dtype=np.float64)
    grad_T[:, 1:] = (T_seq[:, 1:] - T_seq[:, :-1]) / np.maximum(ds_km / 100.0, 1e-3)
    grad_T[:, 0] = grad_T[:, 1]

    M_mass = M_single if M_for_mass is None else M_for_mass
    a_seq = np.sqrt(cfg.GAMMA * cfg.R_AIR * T_seq)
    dt_step = (ds_km * 1000.0) / (M_mass[:, None] * a_seq)
    dm_step = cfg.PRIOR_BURN_RATE * dt_step
    m_rem = np.empty_like(h_seq, dtype=np.float64)
    m_rem[:, 0] = m_entry - 0.5 * dm_step[:, 0]
    for t in range(1, T):
        m_rem[:, t] = m_rem[:, t - 1] - 0.5 * (dm_step[:, t - 1] + dm_step[:, t])

    return np.stack([
        h_seq, T_seq, grad_T, m_rem,
        np.broadcast_to(M_single[:, None], (N, T)),
        np.broadcast_to(L_km[:, None], (N, T)),
    ], axis=2).astype(np.float32)


class PIFuelPotentialNetV12(nn.Module):
    """V12 Zero-Bias Wind-Free Physics-Guided Fuel Potential Network.

    Satisfies three physically consistent algebraic identities by construction:
      1. Zero contrast:       Delta F(M, M) == 0
      2. Antisymmetry:        Delta F(M1, M2) == -Delta F(M2, M1)
      3. Three-point closure: Delta F(M1, M2) + Delta F(M2, M3) == Delta F(M1, M3)
      4. Air-distance wind invariance: independent of horizontal wind W_t.
    """
    def __init__(self, in_dim=6, backbone="MLP", H=None, out_dim=4):
        super().__init__()
        self.backbone_type = backbone
        if backbone == "LSTM":
            H = H or 40
            self.in_proj = nn.Sequential(nn.Linear(in_dim, H), nn.SiLU())
            self.core = nn.LSTM(H, H, num_layers=2, batch_first=True)
        elif backbone == "MLP":
            H = H or 70
            self.in_proj = nn.Sequential(nn.Linear(in_dim, H), nn.SiLU())
            self.core = nn.Sequential(
                nn.Linear(H, H), nn.SiLU(),
                nn.Linear(H, H), nn.SiLU(),
            )
        else:
            raise ValueError(backbone)
        self.H = H
        cat_dim = H * 2
        self.norm = nn.LayerNorm(cat_dim)
        self.step_phi = nn.Sequential(
            nn.Linear(cat_dim, H), nn.SiLU(), nn.Linear(H, out_dim)
        )
        self.logvar_head = nn.Sequential(
            nn.Linear(cat_dim * 2, max(H // 2, 16)), nn.SiLU(),
            nn.Linear(max(H // 2, 16), out_dim),
        )
        nn.init.zeros_(self.step_phi[-1].weight)
        nn.init.zeros_(self.step_phi[-1].bias)
        nn.init.zeros_(self.logvar_head[-1].weight)
        nn.init.constant_(self.logvar_head[-1].bias, -2.0)

    def encode_single(self, x):
        h_in = self.in_proj(x)
        h_core = self.core(h_in)[0] if self.backbone_type == "LSTM" else self.core(h_in)
        h_feat = self.norm(torch.cat([h_core, h_in], dim=2))
        return self.step_phi(h_feat).mean(dim=1), h_feat.mean(dim=1)

    def forward(self, x1, x2):
        phi1, z1 = self.encode_single(x1)
        phi2, z2 = self.encode_single(x2)
        d_mu = phi2 - phi1
        z_sym = torch.cat([0.5 * (z1 + z2), torch.abs(z2 - z1)], dim=1)
        logvar = torch.clamp(self.logvar_head(z_sym), -10.0, 4.0)
        return d_mu, logvar


def eval_metrics(name, pred_kg, true_kg, routes, novel_mask, h_span, std_kg=None, mu_runs_kg=None):
    err_g = np.abs(pred_kg - true_kg) * 1000.0
    sign_ok = (np.sign(pred_kg) == np.sign(true_kg))
    near_mask = np.abs(true_kg) < 0.05
    seed_sd = float("nan")
    if mu_runs_kg is not None and mu_runs_kg.shape[0] > 1:
        seed_sd = float(np.std([(np.abs(mu_runs_kg[s] - true_kg) * 1000.0).mean() for s in range(mu_runs_kg.shape[0])], ddof=1))
    picp95_raw = float((np.abs(true_kg - pred_kg) <= 1.959964 * std_kg).mean() * 100.0) if (std_kg is not None and np.all(std_kg > 0)) else float("nan")
    return dict(
        model=name,
        mae_g=float(err_g.mean()),
        med_g=float(np.median(err_g)),
        rmse_g=float(np.sqrt(np.mean(err_g ** 2))),
        p95_g=float(np.quantile(err_g, 0.95)),
        max_g=float(err_g.max()),
        novel_mae_g=float(err_g[novel_mask].mean()) if novel_mask.any() else float("nan"),
        step_mae_g=float(err_g[h_span > 500.0].mean()) if (h_span > 500.0).any() else float("nan"),
        sign_acc=float(sign_ok.mean() * 100.0),
        sign_errs=int((~sign_ok).sum()),
        near50_acc=float(sign_ok[near_mask].mean() * 100.0) if near_mask.any() else float("nan"),
        mae_B6_g=float(err_g[:, 0].mean()),
        mae_B4_g=float(err_g[:, 1].mean()),
        mae_IAE_g=float(err_g[:, 2].mean()),
        mae_PS_g=float(err_g[:, 3].mean()),
        seed_mae_sd_g=seed_sd,
        picp95_raw=picp95_raw,
    )
