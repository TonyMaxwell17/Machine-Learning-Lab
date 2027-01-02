"""Step 3b (V12): Train Wind-Free Zero-Bias Fuel Potential Networks (PI-FuelPot-MLP-V12 &
PI-FuelPot-LSTM-V12), Minimal Branch-Mass Ablation, and Audit Pruned 21-Term Cubic Prior.

Selects the primary V12 model strictly on frozen `val_es` (never touching holdouts).
Reuses all unaffected V11 baseline predictions cleanly without wasteful full retraining.
Uses CUDA GPU if available with explicit device verification and explicit CPU fallback.
"""
import argparse
import json
import platform
import sys
import time
import numpy as np
import pandas as pd
import torch

import config as cfg
import importlib.util

spec3 = importlib.util.spec_from_file_location("m3", cfg.SCRIPTS_DIR / "03_train_fair_models_and_ablations.py")
m3 = importlib.util.module_from_spec(spec3)
spec3.loader.exec_module(m3)


def train_zero_bias_potential(name, backbone, H, X1_std, X2_std, Y_spec, base_spec, L_scale,
                              tr_idx, val_idx, device, lam_mae=0.15, epochs=100, save_tag=None):
    t0 = time.perf_counter()
    res = Y_spec - base_spec
    r_mu = np.zeros(4, dtype=np.float64)
    r_sd = np.maximum(res[tr_idx].std(axis=0), 1e-6)
    res_std = res / r_sd

    x1_t = torch.tensor(X1_std, dtype=torch.float32, device=device)
    x2_t = torch.tensor(X2_std, dtype=torch.float32, device=device)
    r_t = torch.tensor(res_std, dtype=torch.float32, device=device)
    tr_t = torch.tensor(tr_idx, dtype=torch.long, device=device)
    val_t = torch.tensor(val_idx, dtype=torch.long, device=device)

    def compute_loss(idx, net):
        d_mu, lv = net(x1_t[idx], x2_t[idx])
        err = r_t[idx] - d_mu
        return (0.5 * (err.square() * torch.exp(-lv) + lv) + lam_mae * torch.abs(err)).mean()

    mu_runs, var_runs, states, eps_ran = [], [], [], []
    n_params = 0
    for seed in cfg.SEEDS:
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        net = m3.PIFuelPotentialNetV12(in_dim=X1_std.shape[2], backbone=backbone, H=H, out_dim=4).to(device)
        n_params = sum(p.numel() for p in net.parameters())
        opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
        best_v, best_st, best_ep = 1e18, None, 0
        for ep in range(1, epochs + 1):
            net.train()
            perm = tr_t[torch.randperm(len(tr_t), device=device)]
            for b in perm.split(256):
                opt.zero_grad()
                loss = compute_loss(b, net)
                if ep == 1 and seed == cfg.SEEDS[0]:
                    assert loss.device == device, f"Expected {device}, got {loss.device}"
                loss.backward()
                if ep == 1 and seed == cfg.SEEDS[0]:
                    fg = next(p.grad for p in net.parameters() if p.grad is not None)
                    assert fg.device == device and torch.isfinite(fg).all()
                    if b[0].item() == perm[0].item(): print(name, "gradient", fg.device)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()
            net.eval()
            with torch.no_grad():
                vl = compute_loss(val_t, net).item()
            if vl < best_v:
                best_v, best_st, best_ep = vl, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, ep
            if ep - best_ep >= 18:
                break
        eps_ran.append(best_ep)
        states.append(best_st)
        net.load_state_dict({k: v.to(device) for k, v in best_st.items()})
        net.eval()
        dm_c, lv_c = [], []
        N_tot = len(L_scale)
        with torch.no_grad():
            for s0 in range(0, N_tot, 2048):
                sl = slice(s0, min(s0 + 2048, N_tot))
                dm, lv = net(x1_t[sl], x2_t[sl])
                dm_c.append(dm.cpu().numpy())
                lv_c.append(lv.cpu().numpy())
        mu_s = base_spec + np.concatenate(dm_c, axis=0) * r_sd
        var_s = np.exp(np.concatenate(lv_c, axis=0)) * (r_sd ** 2)
        mu_runs.append(mu_s * L_scale[:, None])
        var_runs.append(var_s * (L_scale[:, None] ** 2))

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t0
    mu_runs = np.stack(mu_runs, axis=0)
    var_runs = np.stack(var_runs, axis=0)
    ens_mu = mu_runs.mean(axis=0)
    aleat_sd = np.sqrt(np.maximum(var_runs.mean(axis=0), 1e-18))
    epist_sd = np.sqrt(np.maximum(mu_runs.var(axis=0), 1e-18))
    tot_sd = np.sqrt(np.maximum(var_runs.mean(axis=0) + mu_runs.var(axis=0), 1e-18))

    if save_tag:
        torch.save({
            "model_id": save_tag,
            "backbone": backbone,
            "H": H,
            "in_dim": int(X1_std.shape[2]),
            "wind_free": True,
            "states": states,
            "r_mu": r_mu,
            "r_sd": r_sd,
            "n_params": n_params,
            "train_s": train_s,
            "epochs_ran": eps_ran,
            "seeds": cfg.SEEDS,
            "device_trained": str(device),
        }, cfg.CKPT_DIR / f"{save_tag}.pt")
    print(f"  [{name:38s}] dev={device.type} | params={n_params:6d} | train={train_s:5.1f}s | ep={np.mean(eps_ran):.0f}", flush=True)
    return dict(
        name=name, tag=save_tag, backbone=backbone, H=H, n_params=n_params, train_s=train_s,
        mu_runs_kg=mu_runs, ens_mu_kg=ens_mu, tot_std_kg=tot_sd,
        aleat_std_kg=aleat_sd, epist_std_kg=epist_sd,
    )


def main(smoke=False):
    cfg.ensure_dirs()
    print(sys.executable, torch.__version__, torch.cuda.is_available())
    device = cfg.get_torch_device(prefer_cuda=True)
    print(f"=== STEP 3b (V12) EXECUTION DEVICE: {device} | PyTorch {torch.__version__} ===", flush=True)
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda})", flush=True)
    else:
        print("  CUDA unavailable; running explicitly on CPU fallback.", flush=True)

    meta_raw = pd.read_csv(cfg.DATA_DERIVED / "parametric_meta.csv")
    main_mask = meta_raw["part"].isin(["train", "dev", "test"]).to_numpy()
    meta = meta_raw[main_mask].reset_index(drop=True)
    npz = np.load(cfg.DATA_DERIVED / "parametric_trajectories.npz")
    l_meta = pd.read_csv(cfg.DATA_DERIVED / "locked_holdout_meta.csv")
    l_npz = np.load(cfg.DATA_DERIVED / "locked_holdout.npz")
    splits = np.load(cfg.DATA_SPLITS / "v12_splits.npz")

    h_all = np.concatenate([npz["h_seq"][main_mask], l_npz["h_seq"]], axis=0)
    T_all = np.concatenate([npz["T_seq"][main_mask], l_npz["T_seq"]], axis=0)
    m_all = np.concatenate([meta["mass_entry"].to_numpy(), l_npz["mass_entry"]], axis=0)
    M1_all = np.concatenate([meta["M1"].to_numpy(), l_npz["M1"]], axis=0)
    M2_all = np.concatenate([meta["M2"].to_numpy(), l_npz["M2"]], axis=0)
    L_all = np.concatenate([meta["L_km"].to_numpy(), l_npz["L_km"]], axis=0)
    Y_all = splits["Y_all"]
    L_scale = splits["L_scale"]
    Y_spec = Y_all / L_scale[:, None]

    tr_idx, val_idx, cal_idx = splits["tr_idx"], splits["val_idx"], splits["cal_idx"]
    oct_idx, lock_idx = splits["oct_idx"], splits["prosp_idx"]

    # 1. Fit & audit pruned 21-term Mach-coupled cubic potential prior
    base_spec_pot, pot_params, cub_audit = m3.fit_pruned_potential_cubic(
        h_all, T_all, m_all, M1_all, M2_all, L_all, Y_spec, tr_idx
    )
    print(f"Pruned Potential Cubic audit: raw={cub_audit['unpruned_cols']} cols "
          f"({cub_audit['unpruned_identically_zero_cols']} zero), active={cub_audit['pruned_active_mach_cols']} "
          f"(rank={cub_audit['pruned_rank']}, cond={cub_audit['pruned_condition_number']:.2f}, "
          f"equiv diff={cub_audit['max_spec_diff_vs_unpruned']:.2e})", flush=True)

    # 2. Build wind-free 6-channel single-Mach tensors (branch-specific mass AND shared-mass ablation)
    X1_nw = m3.build_single_mach_tensor_nowind(h_all, T_all, m_all, M1_all, L_all)
    X2_nw = m3.build_single_mach_tensor_nowind(h_all, T_all, m_all, M2_all, L_all)
    pot_tr_cat = np.concatenate([X1_nw[tr_idx], X2_nw[tr_idx]], axis=0)
    pot_mu = pot_tr_cat.mean(axis=(0, 1), keepdims=True)
    pot_sd = np.maximum(pot_tr_cat.std(axis=(0, 1), keepdims=True), 1e-6)
    X1_nw_std = ((X1_nw - pot_mu) / pot_sd).astype(np.float32)
    X2_nw_std = ((X2_nw - pot_mu) / pot_sd).astype(np.float32)

    # Minimal ablation: shared M_bar mass recursion instead of branch-specific m_rem(M1)/m_rem(M2)
    M_bar = 0.5 * (M1_all + M2_all)
    X1_sm = ((m3.build_single_mach_tensor_nowind(h_all, T_all, m_all, M1_all, L_all, M_for_mass=M_bar) - pot_mu) / pot_sd).astype(np.float32)
    X2_sm = ((m3.build_single_mach_tensor_nowind(h_all, T_all, m_all, M2_all, L_all, M_for_mass=M_bar) - pot_mu) / pot_sd).astype(np.float32)

    if not smoke:
        np.savez(cfg.MODELS_DIR / "scalers.npz", pot_nw_mu=pot_mu, pot_nw_sd=pot_sd)
        np.savez(cfg.MODELS_DIR / "cubic_priors.npz",
                 pot_mu_s=pot_params["mu_s"], pot_sd_s=pot_params["sd_s"], pot_beta=pot_params["beta"])
        (cfg.METRICS_DIR / "cubic_prior_design_audit_v12.json").write_text(
            json.dumps(cub_audit, indent=2), encoding="utf-8"
        )

    ep = 5 if smoke else 100
    res = {}
    res["PI_FuelPot_MLP_NoWind_V12"] = train_zero_bias_potential(
        "PI-FuelPot-MLP-NoWind (31k, V12)", "MLP", 70, X1_nw_std, X2_nw_std,
        Y_spec, base_spec_pot, L_scale, tr_idx, val_idx, device, lam_mae=0.15, epochs=ep,
        save_tag=None if smoke else "PI_FuelPot_MLP_NoWind_V12"
    )
    res["PI_FuelPot_LSTM_NoWind_V12"] = train_zero_bias_potential(
        "PI-FuelPot-LSTM-NoWind (33k, V12)", "LSTM", 40, X1_nw_std, X2_nw_std,
        Y_spec, base_spec_pot, L_scale, tr_idx, val_idx, device, lam_mae=0.15, epochs=ep,
        save_tag=None if smoke else "PI_FuelPot_LSTM_NoWind_V12"
    )
    res["Abl_FuelPot_MLP_SharedMass_V12"] = train_zero_bias_potential(
        "Abl: FuelPot-MLP Shared-Mass", "MLP", 70, X1_sm, X2_sm,
        Y_spec, base_spec_pot, L_scale, tr_idx, val_idx, device, lam_mae=0.15, epochs=ep,
        save_tag=None if smoke else "Abl_FuelPot_MLP_SharedMass_V12"
    )

    if smoke:
        print("SMOKE MODE Step 3b OK!")
        return

    # Evaluate on val_es, oct_retro, and locked_holdout
    val_r, val_h = meta.iloc[val_idx]["route"].to_numpy(), meta.iloc[val_idx]["h_span"].to_numpy()
    oct_r, oct_nov, oct_h = meta.iloc[oct_idx]["route"].to_numpy(), meta.iloc[oct_idx]["novel"].to_numpy(dtype=bool), meta.iloc[oct_idx]["h_span"].to_numpy()
    lk_r, lk_nov, lk_h = l_meta["route"].to_numpy(), l_meta["novel"].to_numpy(dtype=bool), l_meta["h_span"].to_numpy()

    rows_val, rows_oct, rows_lk = [], [], []
    pred_save = {"Y_all": Y_all, "L_scale": L_scale, "base_pot_kg": base_spec_pot * L_scale[:, None]}
    for k, d in res.items():
        pred_save[f"{k}__mu"] = d["ens_mu_kg"]
        pred_save[f"{k}__std"] = d["tot_std_kg"]
        pred_save[f"{k}__aleat"] = d["aleat_std_kg"]
        pred_save[f"{k}__epist"] = d["epist_std_kg"]
        pred_save[f"{k}__runs"] = d["mu_runs_kg"]

        rv = m3.eval_metrics(d["name"], d["ens_mu_kg"][val_idx], Y_all[val_idx], val_r, np.zeros(len(val_idx), dtype=bool), val_h, d["tot_std_kg"][val_idx], d["mu_runs_kg"][:, val_idx])
        ro = m3.eval_metrics(d["name"], d["ens_mu_kg"][oct_idx], Y_all[oct_idx], oct_r, oct_nov, oct_h, d["tot_std_kg"][oct_idx], d["mu_runs_kg"][:, oct_idx])
        rl = m3.eval_metrics(d["name"], d["ens_mu_kg"][lock_idx], Y_all[lock_idx], lk_r, lk_nov, lk_h, d["tot_std_kg"][lock_idx], d["mu_runs_kg"][:, lock_idx])
        for row in (rv, ro, rl):
            row["tag"] = k
            row["n_params"] = d["n_params"]
            row["train_s"] = d["train_s"]
        rows_val.append(rv); rows_oct.append(ro); rows_lk.append(rl)
        print(f"  {d['name']:36s} | val={rv['mae_g']:5.2f}g | Oct={ro['mae_g']:5.2f}g (Med {ro['med_g']:4.2f}g, N50 {ro['near50_acc']:5.1f}%) "
              f"| Locked={rl['mae_g']:5.2f}g (Med {rl['med_g']:4.2f}g, N50 {rl['near50_acc']:5.1f}%)", flush=True)

    # Strict frozen-val_es primary model selection between wind-free MLP and LSTM
    cand_val = [r for r in rows_val if r["tag"] in ("PI_FuelPot_MLP_NoWind_V12", "PI_FuelPot_LSTM_NoWind_V12")]
    cand_val_sorted = sorted(cand_val, key=lambda r: r["mae_g"])
    primary_tag = cand_val_sorted[0]["tag"]
    selection_info = {
        "selection_split": "val_es (6 route-disjoint Sep routes, 567 scenarios)",
        "primary_model_tag": primary_tag,
        "primary_model_name": cand_val_sorted[0]["model"],
        "primary_val_mae_g": cand_val_sorted[0]["mae_g"],
        "runner_up_tag": cand_val_sorted[1]["tag"],
        "runner_up_val_mae_g": cand_val_sorted[1]["mae_g"],
        "hardware": {
            "python": platform.python_version(),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "cpu": platform.processor(),
            "device": str(device),
        },
    }
    (cfg.METRICS_DIR / "primary_model_selection_v12.json").write_text(json.dumps(selection_info, indent=2), encoding="utf-8")
    pd.DataFrame(rows_val).to_csv(cfg.METRICS_DIR / "v12_nowind_val.csv", index=False)
    pd.DataFrame(rows_oct).to_csv(cfg.METRICS_DIR / "v12_nowind_oct.csv", index=False)
    pd.DataFrame(rows_lk).to_csv(cfg.METRICS_DIR / "v12_nowind_locked.csv", index=False)
    np.savez_compressed(cfg.PRED_DIR / "v12_nowind_predictions.npz", **pred_save)
    print(f"\nPRIMARY V12 MODEL SELECTED STRICTLY ON val_es: {primary_tag} (val MAE={cand_val_sorted[0]['mae_g']:.2f} g)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    main(smoke=args.smoke)
