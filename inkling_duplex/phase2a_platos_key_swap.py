"""Track 2a: Plato's Key Cross-Family Backbone Swap (Frozen NVFP4 Inkling 2 Mini -> Frozen Sesame CSM-1B).

Tests zero-gradient Orthogonal Procrustes rotation (+ global scale), 256-PCA Procrustes,
rescaled Ridge, and a tiny MLP warm-started from Procrustes across CSM layers [0, 4, 6, 8, 12, 16].
Generates real 24 kHz audio from frozen CSM-1B using ONLY Inkling's rotated coda states (zero reply text!)
and gates every configuration on free-running faster-whisper WER and word recall!
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from faster_whisper import WhisperModel as FasterWhisper
from transformers import AutoProcessor, AutoTokenizer, CsmForConditionalGeneration

CSM_ID = "unsloth/csm-1b"
INK_MODEL = os.environ.get("INK_MODEL", "/mnt/models/inkling2-mini-unbound-v3.1")


def norm_words(s: str) -> list[str]:
    s = re.sub(r"[^a-z0-9\s]", " ", s.lower())
    return s.split()


def edit_distance(a: list[str], b: list[str]) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


def score_wer_recall(ref: str, hyp: str) -> tuple[float, float]:
    r = norm_words(ref)
    h = norm_words(hyp)
    if not r:
        return 0.0, 1.0
    wer = edit_distance(r, h) / len(r)
    # Multiset word recall (matching encoder-free-speech.pdf §4)
    from collections import Counter

    rc, hc = Counter(r), Counter(h)
    matched = sum(min(rc[w], hc[w]) for w in rc)
    return wer, matched / len(r)


def align_token_pairs(
    rows: list[dict],
    ink_data: dict,
    csm_data: dict,
    ink_layer: str,
    csm_layer: str,
    ink_tok,
    csm_tok,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build exact 1:1 token-level (h_ink, h_csm) pairs across shared training sentences via monotonic char alignment."""
    xs, ys = [], []
    for row in rows:
        if row["split"] != "train":
            continue
        rid = row["id"]
        if rid not in ink_data or rid not in csm_data:
            continue
        ink_ids = ink_data[rid]["token_ids"].tolist()
        csm_ids = csm_data[rid]["token_ids"].tolist()
        h_ink = ink_data[rid][ink_layer].float()
        h_csm = csm_data[rid][csm_layer].float()

        # Exact char-offset match: decode each piece and pair tokens whose normalized stripped text & relative position match!
        ink_pieces = [ink_tok.decode([t]) for t in ink_ids]
        csm_pieces = [csm_tok.decode([t]) for t in csm_ids]
        if len(ink_pieces) == len(csm_pieces):
            # When sentence tokenizations have identical length, verify pieces match closely and take all!
            for i in range(len(ink_pieces)):
                if ink_pieces[i].strip().lower() == csm_pieces[i].strip().lower():
                    xs.append(h_ink[i])
                    ys.append(h_csm[i])
        else:
            # Map by cumulative char span in the text
            def spans(pieces):
                out, cur = [], 0
                for idx, p in enumerate(pieces):
                    out.append((cur, cur + len(p), p.strip().lower(), idx))
                    cur += len(p)
                return out

            sp_i = spans(ink_pieces)
            sp_c = {(a, b, s): idx for a, b, s, idx in spans(csm_pieces) if s}
            for a, b, s, idx_i in sp_i:
                if s and (a, b, s) in sp_c:
                    xs.append(h_ink[idx_i])
                    ys.append(h_csm[sp_c[(a, b, s)]])
    return torch.stack(xs, dim=0), torch.stack(ys, dim=0)


def fit_procrustes(X: torch.Tensor, Y: torch.Tensor, pca_k: int | None = None) -> dict:
    """Plato's Key closed-form Orthogonal Procrustes rotation + single global scale."""
    X64 = X.to(torch.float64)
    Y64 = Y.to(torch.float64)
    mu_x = X64.mean(dim=0)
    mu_y = Y64.mean(dim=0)
    Xc = X64 - mu_x
    Yc = Y64 - mu_y

    if pca_k is not None:
        # Compress Xc to top pca_k principal components first (Gianni vault PCA test!)
        _, _, Vx = torch.linalg.svd(Xc, full_matrices=False)
        Px = Vx[:pca_k].T  # (Dx, k)
        Xc_proj = (Xc @ Px) @ Px.T
    else:
        Xc_proj = Xc

    # Cross-covariance M = Xc^T Yc (Dx, Dy); SVD -> R = U @ Vh (semi-orthogonal!)
    M = Xc_proj.T @ Yc
    U, _, Vh = torch.linalg.svd(M, full_matrices=False)
    R = U @ Vh  # (Dx, Dy), R^T R = I_Dy
    if pca_k is not None:
        R = Px @ (Px.T @ R)

    rot = Xc @ R
    scale = float(Yc.norm().item() / (rot.norm().item() + 1e-12))
    pred = rot * scale
    ccos = float(F.cosine_similarity(pred, Yc, dim=-1).mean().item())
    return {
        "W": (R * scale).to(torch.float32),
        "mu_x": mu_x.to(torch.float32),
        "mu_y": mu_y.to(torch.float32),
        "scale": scale,
        "train_ccos": ccos,
    }


def fit_rescaled_ridge(X: torch.Tensor, Y: torch.Tensor, alpha: float = 100.0) -> dict:
    """Centered Ridge + Plato's Key global norm rescaling."""
    X64 = X.to(torch.float64)
    Y64 = Y.to(torch.float64)
    mu_x = X64.mean(dim=0)
    mu_y = Y64.mean(dim=0)
    Xc = X64 - mu_x
    Yc = Y64 - mu_y
    U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    filt = S / (S * S + alpha)
    W = Vh.T @ (filt[:, None] * (U.T @ Yc))
    pred_raw = Xc @ W
    scale = float(Yc.norm().item() / (pred_raw.norm().item() + 1e-12))
    pred = pred_raw * scale
    ccos = float(F.cosine_similarity(pred, Yc, dim=-1).mean().item())
    return {
        "W": (W * scale).to(torch.float32),
        "mu_x": mu_x.to(torch.float32),
        "mu_y": mu_y.to(torch.float32),
        "scale": scale,
        "train_ccos": ccos,
    }


def fit_mlp_bridge(X: torch.Tensor, Y: torch.Tensor, proc: dict, device: torch.device, steps: int = 800) -> nn.Module:
    """Tiny residual MLP bridge warm-started from Plato's Key Procrustes rotation (~10s on 4060 Ti!)."""
    dx, dy = X.shape[1], Y.shape[1]

    class ResidualBridge(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mu_x", proc["mu_x"].clone())
            self.register_buffer("mu_y", proc["mu_y"].clone())
            self.lin = nn.Linear(dx, dy, bias=False)
            self.lin.weight.data.copy_(proc["W"].T)
            self.mlp = nn.Sequential(
                nn.LayerNorm(dx),
                nn.Linear(dx, 1024),
                nn.GELU(),
                nn.Linear(1024, dy),
            )
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xc = x.float() - self.mu_x
            return self.mu_y + self.lin(xc) + self.mlp(xc)

    net = ResidualBridge().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    X_dev = X.to(device, dtype=torch.float32)
    Y_dev = Y.to(device, dtype=torch.float32)
    N = X_dev.shape[0]
    bs = 512
    for step in range(steps):
        idx = torch.randint(0, N, (bs,), device=device)
        pred = net(X_dev[idx])
        yb = Y_dev[idx]
        loss = F.smooth_l1_loss(pred, yb) + 1.5 * (1.0 - F.cosine_similarity(pred - net.mu_y, yb - net.mu_y, dim=-1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net.eval()


def apply_linear(m: dict, x: torch.Tensor) -> torch.Tensor:
    return (x.float() - m["mu_x"]) @ m["W"] + m["mu_y"]


@torch.inference_mode()
def generate_csm_with_injection(
    csm_model: CsmForConditionalGeneration,
    pre_ids: list[int],
    suf_ids: list[int],
    space_id: int,
    injected_states: torch.Tensor | None,
    csm_layer_idx: int,
    native_text_ids: list[int] | None = None,
    max_new_tokens: int = 120,
) -> np.ndarray:
    """Generate 24 kHz audio from frozen CSM-1B.
    If native_text_ids is provided: runs normal text-conditioned CSM-1B (oracle baseline).
    Otherwise: passes dummy spaces in the reply span and patches `injected_states` at `csm_layer_idx`!
    """
    device = next(csm_model.parameters()).device
    if native_text_ids is not None:
        full_ids = pre_ids + native_text_ids + suf_ids
        inp = torch.tensor([full_ids], dtype=torch.long, device=device)
        out = csm_model.generate(
            input_ids=inp,
            attention_mask=torch.ones_like(inp),
            output_audio=True,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.6,
            top_k=50,
            depth_decoder_do_sample=True,
            depth_decoder_temperature=0.6,
            depth_decoder_top_k=50,
        )
        wav = out[0].float().cpu().numpy()
        return wav

    assert injected_states is not None
    n_slots = injected_states.shape[0]
    s, e = len(pre_ids), len(pre_ids) + n_slots
    full_ids = pre_ids + [space_id] * n_slots + suf_ids
    inp = torch.tensor([full_ids], dtype=torch.long, device=device)
    inj = injected_states.to(device=device, dtype=torch.bfloat16)

    state_flag = {"patched": False}
    handle = None

    if csm_layer_idx == 0:
        # Patch right at embed_text_tokens output during prefill
        def hook_embed(_mod, _args, output):
            if (not state_flag["patched"]) and output.shape[1] == len(full_ids):
                state_flag["patched"] = True
                out_c = output.clone()
                out_c[0, s:e] = inj
                return out_c
            return output

        handle = csm_model.embed_text_tokens.register_forward_hook(hook_embed)
    else:
        # Patch output of backbone_model.layers[csm_layer_idx - 1] during prefill
        target_mod = csm_model.backbone_model.layers[csm_layer_idx - 1]

        def hook_layer(_mod, _args, output):
            hs = output[0] if isinstance(output, tuple) else output
            if (not state_flag["patched"]) and hs.shape[1] == len(full_ids):
                state_flag["patched"] = True
                hs_c = hs.clone()
                hs_c[0, s:e] = inj
                return (hs_c, *output[1:]) if isinstance(output, tuple) else hs_c
            return output

        handle = target_mod.register_forward_hook(hook_layer)

    try:
        out = csm_model.generate(
            input_ids=inp,
            attention_mask=torch.ones_like(inp),
            output_audio=True,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.6,
            top_k=50,
            depth_decoder_do_sample=True,
            depth_decoder_temperature=0.6,
            depth_decoder_top_k=50,
        )
    finally:
        if handle is not None:
            handle.remove()

    assert state_flag["patched"], f"Injection hook never fired at layer {csm_layer_idx}!"
    return out[0].float().cpu().numpy()


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    root = Path(__file__).resolve().parent.parent
    p2a = root / "data" / "phase2a"
    wav_dir = p2a / "eval_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    rows = json.loads((p2a / "shared_texts.json").read_text())
    eval_rows = [r for r in rows if r["split"] == "eval"]
    ink_data = torch.load(str(p2a / "inkling_coda.pt"), map_location="cpu", weights_only=False)
    csm_pkg = torch.load(str(p2a / "csm_hidden.pt"), map_location="cpu", weights_only=False)
    csm_data = csm_pkg["data"]
    pre_ids, suf_ids = csm_pkg["pre_ids"], csm_pkg["suf_ids"]

    ink_tok = AutoTokenizer.from_pretrained(INK_MODEL)
    csm_proc = AutoProcessor.from_pretrained(CSM_ID)
    csm_tok = csm_proc.tokenizer
    space_id = csm_tok.encode(" ", add_special_tokens=False)[0]

    print("Loading CSM-1B + faster-whisper (base.en) on GPU...", flush=True)
    csm_model = CsmForConditionalGeneration.from_pretrained(CSM_ID, dtype=torch.bfloat16).to(device).eval()
    # Fix transformers 5.x missing weight tie on unsloth/csm-1b: tie backbone audio embeddings to depth decoder embeddings!
    csm_model.backbone_model.embed_tokens.embed_audio_tokens.weight.data.copy_(
        csm_model.depth_decoder.model.embed_tokens.weight.data
    )
    whisper = FasterWhisper("base.en", device="cuda", compute_type="float16")

    def transcribe(wav24: np.ndarray, save_path: Path | None = None) -> str:
        if save_path is not None:
            sf.write(str(save_path), np.clip(wav24, -1.0, 1.0), 24000, subtype="PCM_16")
        # faster-whisper expects 16 kHz float32
        import librosa

        wav16 = librosa.resample(wav24.astype(np.float32), orig_sr=24000, target_sr=16000)
        segs, _ = whisper.transcribe(wav16, language="en", beam_size=1)
        return " ".join(s.text.strip() for s in segs).strip()

    report: dict = {"oracle": {}, "layer_sweep": {}, "methods": {}}

    # 1. Oracle native CSM-1B baseline (first 15 eval clips for speed, full 30 for winners!)
    print("\n=== 1. CSM-1B Native Text Oracle Baseline (n=15) ===", flush=True)
    eval15 = eval_rows[:15]
    o_wers, o_recs, o_samps = [], [], []
    for row in eval15:
        torch.manual_seed(0)
        body_ids = csm_tok.encode(row["text"], add_special_tokens=False)
        wav = generate_csm_with_injection(csm_model, pre_ids, suf_ids, space_id, None, 0, native_text_ids=body_ids)
        hyp = transcribe(wav, wav_dir / f"oracle_{row['id']}.wav")
        w, rec = score_wer_recall(row["text"], hyp)
        o_wers.append(w)
        o_recs.append(rec)
        if len(o_samps) < 5:
            o_samps.append({"ref": row["text"], "hyp": hyp, "wer": round(w, 3), "rec": round(rec, 3)})
    report["oracle"] = {"wer": round(float(np.mean(o_wers)), 4), "recall": round(float(np.mean(o_recs)), 4), "samples": o_samps}
    print(f"  [CSM native oracle] mean WER={np.mean(o_wers):.3f} | word recall={100*np.mean(o_recs):.1f}%", flush=True)

    # 2. Layer sweep: Inkling (L18, L23) -> CSM (L0, L4, L6, L8, L12, L16) via Plato's Key Procrustes!
    print("\n=== 2. Plato's Key Layer Sweep (Closed-Form Orthogonal Procrustes + Scale, n=10 clips/config) ===", flush=True)
    eval10 = eval_rows[:10]
    best_cfg = (1e9, "l23", 4)
    for ink_l in ("l18", "l23"):
        for csm_l in (0, 4, 6, 8, 12, 16):
            X, Y = align_token_pairs(rows, ink_data, csm_data, ink_l, f"h{csm_l}", ink_tok, csm_tok)
            proc = fit_procrustes(X, Y)
            wers, recs = [], []
            sample_hyps = []
            for row in eval10:
                torch.manual_seed(0)
                inj = apply_linear(proc, ink_data[row["id"]][ink_l])
                wav = generate_csm_with_injection(csm_model, pre_ids, suf_ids, space_id, inj, csm_l)
                hyp = transcribe(wav)
                w, rec = score_wer_recall(row["text"], hyp)
                wers.append(w)
                recs.append(rec)
                if len(sample_hyps) < 2:
                    sample_hyps.append(f"{row['id']}: {hyp[:55]!r}")
            mw, mr = float(np.mean(wers)), float(np.mean(recs))
            key = f"{ink_l}_to_csmL{csm_l}"
            report["layer_sweep"][key] = {
                "n_pairs": int(X.shape[0]),
                "train_ccos": round(proc["train_ccos"], 4),
                "wer": round(mw, 4),
                "recall": round(mr, 4),
                "ex": sample_hyps,
            }
            print(
                f"  [{key:14s}] pairs={X.shape[0]:5d} ccos={proc['train_ccos']:.3f} | "
                f"WER={mw:.3f} recall={100*mr:5.1f}% | {' ; '.join(sample_hyps)}",
                flush=True,
            )
            if mw < best_cfg[0]:
                best_cfg = (mw, ink_l, csm_l)

    _, best_ink_l, best_csm_l = best_cfg
    print(f"\n=== 3. Full 30-clip Method Comparison at Best Depth: {best_ink_l} -> CSM L{best_csm_l} ===", flush=True)
    X, Y = align_token_pairs(rows, ink_data, csm_data, best_ink_l, f"h{best_csm_l}", ink_tok, csm_tok)
    m_proc = fit_procrustes(X, Y)
    m_pca256 = fit_procrustes(X, Y, pca_k=256)
    m_ridge = fit_rescaled_ridge(X, Y, alpha=100.0)
    m_mlp = fit_mlp_bridge(X, Y, m_proc, device=device, steps=1000)

    for mname, fn in [
        ("procrustes", lambda x: apply_linear(m_proc, x)),
        ("procrustes_pca256", lambda x: apply_linear(m_pca256, x)),
        ("rescaled_ridge", lambda x: apply_linear(m_ridge, x)),
        ("mlp_warmstart", lambda x: m_mlp(x.to(device)).cpu()),
        ("shuffled_ctrl", lambda x: apply_linear(m_proc, x)),
    ]:
        wers, recs, samps = [], [], []
        for idx, row in enumerate(eval_rows):
            torch.manual_seed(0)
            src_id = eval_rows[(idx + 7) % len(eval_rows)]["id"] if mname == "shuffled_ctrl" else row["id"]
            inj = fn(ink_data[src_id][best_ink_l])
            wav_p = (wav_dir / f"{mname}_{row['id']}.wav") if (idx < 8 and mname in ("procrustes", "rescaled_ridge", "mlp_warmstart")) else None
            wav = generate_csm_with_injection(csm_model, pre_ids, suf_ids, space_id, inj, best_csm_l)
            hyp = transcribe(wav, wav_p)
            w, rec = score_wer_recall(row["text"], hyp)
            wers.append(w)
            recs.append(rec)
            if len(samps) < 6:
                samps.append({"id": row["id"], "ref": row["text"], "hyp": hyp, "wer": round(w, 3), "rec": round(rec, 3)})
        mw, mr = float(np.mean(wers)), float(np.mean(recs))
        report["methods"][mname] = {"wer": round(mw, 4), "recall": round(mr, 4), "best_pair": f"{best_ink_l}->L{best_csm_l}", "samples": samps}
        print(f"  [{mname:18s}] WER={mw:.3f} | word recall={100*mr:5.1f}% | ex0: {samps[0]['hyp'][:65]!r}", flush=True)

    out_json = p2a / "phase2a_report.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"\nSaved Track 2a report to {out_json} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
