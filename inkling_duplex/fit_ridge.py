"""Closed-form float64 SVD Ridge regression with exact Leave-One-Out (LOO) alpha selection."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import torch

ALPHAS = [10.0**p for p in (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0)]


def fit_ridge_loo(X: torch.Tensor, Y: torch.Tensor, alphas: list[float] = ALPHAS, n_folds: int = 5) -> dict:
    """Fit centered Ridge Y ~= (X - mu_x) @ W + mu_y with exact K-fold CV alpha selection (immune to Dx > N).

    Args:
        X: (N, Dx) tensor
        Y: (N, Dy) tensor
    Returns:
        dict with W (Dx, Dy), mu_x (Dx,), mu_y (Dy,), best_alpha, loo_r2 (cv_r2), train_r2
    """
    X64 = X.to(torch.float64)
    Y64 = Y.to(torch.float64)
    n, dx = X64.shape

    # Deterministic 5-fold split
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(n, generator=g)
    fold_sizes = [n // n_folds + (1 if i < n % n_folds else 0) for i in range(n_folds)]
    folds = torch.split(perm, fold_sizes)

    cv_sq_err = {a: 0.0 for a in alphas}
    cv_tot_var = 0.0

    for f_idx in range(n_folds):
        val_idx = folds[f_idx]
        tr_idx = torch.cat([folds[j] for j in range(n_folds) if j != f_idx])
        X_tr, Y_tr = X64[tr_idx], Y64[tr_idx]
        X_va, Y_va = X64[val_idx], Y64[val_idx]

        mx = X_tr.mean(dim=0)
        my = Y_tr.mean(dim=0)
        Xtc = X_tr - mx
        Ytc = Y_tr - my
        Xvc = X_va - mx
        Yvc = Y_va - my
        cv_tot_var += float((Yvc * Yvc).sum().item())

        # Thin SVD on training fold: Xtc = U @ diag(S) @ Vh
        U, S, Vh = torch.linalg.svd(Xtc, full_matrices=False)
        UtY = U.T @ Ytc          # (r, Dy)
        XvV = Xvc @ Vh.T         # (N_val, r)
        S2 = S * S

        for alpha in alphas:
            filt = S / (S2 + alpha)  # (r,)
            pred_va = XvV @ (filt[:, None] * UtY)
            cv_sq_err[alpha] += float(((Yvc - pred_va) ** 2).sum().item())

    best_alpha = min(alphas, key=lambda a: cv_sq_err[a])
    cv_r2 = 1.0 - cv_sq_err[best_alpha] / (cv_tot_var + 1e-12)

    # Final fit on full dataset with best_alpha
    mu_x = X64.mean(dim=0)
    mu_y = Y64.mean(dim=0)
    Xc = X64 - mu_x
    Yc = Y64 - mu_y
    y_var = float((Yc * Yc).mean().item()) + 1e-12
    U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    UtY = U.T @ Yc
    S2 = S * S
    filt_w = S / (S2 + best_alpha)
    W = Vh.T @ (filt_w[:, None] * UtY)
    Y_hat_best = Xc @ W
    train_mse = float(((Yc - Y_hat_best) ** 2).mean().item())

    return {
        "W": W.to(torch.float32),
        "mu_x": mu_x.to(torch.float32),
        "mu_y": mu_y.to(torch.float32),
        "best_alpha": best_alpha,
        "loo_mse": cv_sq_err[best_alpha] / max(1, n * int(Y.shape[1])),
        "loo_r2": cv_r2,
        "train_r2": 1.0 - train_mse / y_var,
        "n_samples": n,
        "dx": dx,
        "dy": int(Y.shape[1]),
    }


def apply_ridge(model: dict, X: torch.Tensor) -> torch.Tensor:
    """Apply fitted Ridge dict to X (..., Dx) -> (..., Dy)."""
    X32 = X.to(torch.float32)
    return (X32 - model["mu_x"]) @ model["W"] + model["mu_y"]


def bin_target(seq: torch.Tensor, k: int) -> torch.Tensor:
    """Pool (L, D) target L5/L0 hidden-state span into (k, D) equal contiguous bins."""
    t, d = seq.shape
    if t == 0:
        return torch.zeros((k, d), dtype=seq.dtype)
    if t < k:
        idx = torch.linspace(0, t - 1, steps=k).round().long()
        return seq[idx]
    edges = [int(round(i * t / k)) for i in range(k + 1)]
    out = []
    for i in range(k):
        a, b = edges[i], edges[i + 1]
        if b <= a:
            b = min(t, a + 1)
        out.append(seq[a:b].float().mean(dim=0))
    return torch.stack(out, dim=0)


def get_audio_mat(audio_feats: dict, encoder: str, k: int, keys: list[str]) -> torch.Tensor:
    """Return (N, K, D_audio) float32 tensor for chosen encoder ('whisper', 'wavlm_mid', 'wavlm_top', 'fused')."""
    rows = []
    for key in keys:
        if encoder == "whisper":
            x = audio_feats["whisper"][k][key].float()
        elif encoder == "wavlm_mid":
            x = audio_feats["wavlm_mid"][k][key].float()
        elif encoder == "wavlm_top":
            x = audio_feats["wavlm_top"][k][key].float()
        elif encoder == "wavlm_both":
            x = torch.cat(
                [audio_feats["wavlm_mid"][k][key].float(), audio_feats["wavlm_top"][k][key].float()],
                dim=-1,
            )
        elif encoder == "fused":
            # Standardize scale roughly by L2-normalizing each modality per bin before concat
            w = audio_feats["whisper"][k][key].float()
            vm = audio_feats["wavlm_mid"][k][key].float()
            vt = audio_feats["wavlm_top"][k][key].float()
            w = w / (w.norm(dim=-1, keepdim=True) + 1e-6)
            vm = vm / (vm.norm(dim=-1, keepdim=True) + 1e-6)
            vt = vt / (vt.norm(dim=-1, keepdim=True) + 1e-6)
            x = torch.cat([w, vm, vt], dim=-1)
        else:
            raise ValueError(f"Unknown encoder: {encoder}")
        rows.append(x)
    return torch.stack(rows, dim=0)  # (N, K, D)


def fit_suite(
    audio_feats: dict,
    l5_targets: dict,
    train_keys: list[str],
    eval_keys: list[str],
    ks: tuple[int, ...] = (1, 4, 8),
    encoders: tuple[str, ...] = ("whisper", "wavlm_both", "fused"),
) -> dict:
    """Fit shared-slot and joint Ridge maps for L5 (and L0) and generate eval predictions + NN-snap controls."""
    results = {"models": {}, "preds": {}, "metrics": {}}

    for k in ks:
        # Build (N, K, 2304) L5 and L0 targets
        Y5_train = torch.stack([bin_target(l5_targets["l5"][key], k) for key in train_keys], dim=0)
        Y0_train = torch.stack([bin_target(l5_targets["l0"][key], k) for key in train_keys], dim=0)
        N, _, D = Y5_train.shape

        # Compute mean L0 embedding across all training tokens (clean neutral L0 fallback)
        mean_l0 = Y0_train.reshape(-1, D).mean(dim=0)
        results.setdefault("mean_l0", {})[k] = mean_l0.to(torch.float16)

        # Precompute training target bank for nearest-neighbor snap control (@latakian_ 4/n falsification)
        Y5_bank_flat = Y5_train.reshape(N, k * D)
        Y5_bank_norm = Y5_bank_flat / (Y5_bank_flat.norm(dim=-1, keepdim=True) + 1e-8)

        for enc in encoders:
            X_train = get_audio_mat(audio_feats, enc, k, train_keys)  # (N, K, Da)
            X_eval = get_audio_mat(audio_feats, enc, k, eval_keys)  # (M, K, Da)
            Da = X_train.shape[-1]

            # 1) Shared-slot Ridge: (N*K, Da) -> (N*K, D) — 1 matmul reused across all slots/chunks!
            m5_shared = fit_ridge_loo(X_train.reshape(N * k, Da), Y5_train.reshape(N * k, D))
            m0_shared = fit_ridge_loo(X_train.reshape(N * k, Da), Y0_train.reshape(N * k, D))

            pred5_shared = apply_ridge(m5_shared, X_eval)  # (M, K, D)
            pred0_shared = apply_ridge(m0_shared, X_eval)  # (M, K, D)

            # Nearest-neighbor snap control on predicted L5
            p_flat = pred5_shared.reshape(len(eval_keys), k * D)
            p_norm = p_flat / (p_flat.norm(dim=-1, keepdim=True) + 1e-8)
            nn_idx = (p_norm @ Y5_bank_norm.T).argmax(dim=-1)
            pred5_nn = Y5_train[nn_idx]  # (M, K, D)

            tag = f"{enc}_k{k}_shared"
            results["metrics"][tag] = {
                "l5_loo_r2": round(m5_shared["loo_r2"], 4),
                "l5_train_r2": round(m5_shared["train_r2"], 4),
                "l5_alpha": m5_shared["best_alpha"],
                "l0_loo_r2": round(m0_shared["loo_r2"], 4),
            }
            results["models"][tag] = {"l5": m5_shared, "l0": m0_shared}
            results["preds"][tag] = {
                key: {
                    "l5": pred5_shared[i].to(torch.float16),
                    "l0": pred0_shared[i].to(torch.float16),
                    "l5_nn": pred5_nn[i].to(torch.float16),
                }
                for i, key in enumerate(eval_keys)
            }
            print(
                f"  [{tag:20s}] L5 LOO R2={m5_shared['loo_r2']:.4f} (train={m5_shared['train_r2']:.4f}, "
                f"alpha={m5_shared['best_alpha']:.1e}) | L0 LOO R2={m0_shared['loo_r2']:.4f}"
            )

            # 2) Joint-K Ridge (for K > 1): (N, K*Da) -> (N, K*D)
            if k > 1:
                m5_joint = fit_ridge_loo(X_train.reshape(N, k * Da), Y5_train.reshape(N, k * D))
                pred5_joint = apply_ridge(m5_joint, X_eval.reshape(len(eval_keys), k * Da)).reshape(
                    len(eval_keys), k, D
                )
                jtag = f"{enc}_k{k}_joint"
                results["metrics"][jtag] = {
                    "l5_loo_r2": round(m5_joint["loo_r2"], 4),
                    "l5_train_r2": round(m5_joint["train_r2"], 4),
                    "l5_alpha": m5_joint["best_alpha"],
                }
                results["models"][jtag] = {"l5": m5_joint}
                results["preds"][jtag] = {
                    key: {
                        "l5": pred5_joint[i].to(torch.float16),
                        "l0": pred0_shared[i].to(torch.float16),
                    }
                    for i, key in enumerate(eval_keys)
                }
                print(
                    f"  [{jtag:20s}] L5 LOO R2={m5_joint['loo_r2']:.4f} (train={m5_joint['train_r2']:.4f}, "
                    f"alpha={m5_joint['best_alpha']:.1e})"
                )

    return results


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_root = root / "data"
    audio_feats = torch.load(str(data_root / "phase0_audio_feats.pt"), map_location="cpu", weights_only=False)
    l5_targets = torch.load(str(data_root / "phase0_inkling_l5.pt"), map_location="cpu", weights_only=False)

    mac_dir = data_root / "phase0_mac"
    sub_dir = data_root / "phase0_sub"

    speech_train = [r["id"] for r in json.loads((sub_dir / "speech_train.json").read_text())]
    qa_eval = [r["id"] for r in json.loads((mac_dir / "qa_manifest.json").read_text())]
    order_manifest = json.loads((mac_dir / "order_manifest.json").read_text())
    order_clips = [f"{r['id']}_a" for r in order_manifest] + [f"{r['id']}_b" for r in order_manifest]
    acoustic_train = [r["id"] for r in json.loads((sub_dir / "acoustic_train.json").read_text())]
    acoustic_eval = [r["id"] for r in json.loads((sub_dir / "acoustic_eval.json").read_text())]

    print("=== Fitting SPEECH Ridge Suite (train=500 LibriSpeech -> eval=60 QA + 40 Order clips) ===")
    speech_res = fit_suite(
        audio_feats,
        l5_targets,
        train_keys=speech_train,
        eval_keys=qa_eval + order_clips,
        ks=(1, 4, 8),
        encoders=("whisper", "wavlm_both", "fused"),
    )

    print("\n=== Fitting ACOUSTIC Ridge Suite (train=300 DSP-LibriSpeech -> eval=150 held-out minimal pairs) ===")
    acoustic_res = fit_suite(
        audio_feats,
        l5_targets,
        train_keys=acoustic_train,
        eval_keys=acoustic_eval,
        ks=(4, 8),
        encoders=("whisper", "wavlm_both", "fused"),
    )

    out_path = data_root / "phase0_ridge_preds.pt"
    tmp = out_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "speech_metrics": speech_res["metrics"],
            "speech_preds": speech_res["preds"],
            "speech_mean_l0": speech_res["mean_l0"],
            "acoustic_metrics": acoustic_res["metrics"],
            "acoustic_preds": acoustic_res["preds"],
            "acoustic_mean_l0": acoustic_res["mean_l0"],
        },
        str(tmp),
    )
    os.replace(tmp, out_path)
    (data_root / "phase0_ridge_metrics.json").write_text(
        json.dumps({"speech": speech_res["metrics"], "acoustic": acoustic_res["metrics"]}, indent=2)
    )
    print(f"\nSaved Ridge predictions to {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
