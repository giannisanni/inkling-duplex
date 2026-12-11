"""Phase 4b Evaluation: Free-running Whisper WER & Streaming TTFA for Speaker-Locked ex04 and Jenny checkpoints."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, AutoTokenizer

from inkling_duplex.phase2b_prep_ljspeech import INK_MODEL
from inkling_duplex.phase4_prep_data import MEL_SR
from inkling_duplex.phase4_train_ar_mel import PATCH_DIM, REF_PATCHES
from inkling_duplex.phase4b_train_ar_mel import CausalARMelPatchTalkerV2
from inkling_duplex.vocos_24k import Vocos24k

WHISPER_EVAL = "openai/whisper-large-v3-turbo"


def _norm_words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", (s or "").lower())


def wer_and_recall(ref: str, hyp: str) -> tuple[float, float]:
    rw, hw = _norm_words(ref), _norm_words(hyp)
    if not rw:
        return 0.0, 1.0
    m, n = len(rw), len(hw)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if rw[i - 1] == hw[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    w = dp[n] / float(m)
    hs = set(hw)
    rec = sum(1 for x in rw if x in hs) / float(m)
    return w, rec


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--speaker", type=str, default="expresso_ex04")
    ap.add_argument("--tag", type=str, default="p4b_ex04")
    ap.add_argument("--cfg", type=float, default=2.5)
    ap.add_argument("--steps", type=int, default=20)
    args = ap.parse_args()

    device = torch.device("cuda")
    root = Path(__file__).resolve().parent.parent
    p4 = root / "data" / "phase4"
    p4b = root / "data" / "phase4b"
    out_dir = p4b / f"eval_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    mu = ck["mu_mel"].to(device)
    std = ck["std_mel"].to(device)
    model = CausalARMelPatchTalkerV2().to(device).eval()
    model.load_state_dict(ck["state_dict"])
    vocos = Vocos24k.from_pretrained().to(device).eval()
    emb_table = torch.load(str(root / "data" / "phase2b" / "inkling_embed_tokens.pt"), map_location="cpu", weights_only=False)
    ink_tok = AutoTokenizer.from_pretrained(INK_MODEL)

    # Single locked speaker prefix (zero style-swapping drift!)
    if args.speaker == "expresso_ex04":
        raw_ref = ck["ex04_style_refs"].get("default")
        if raw_ref is None:
            raw_ref = ck["spk_refs"]["expresso_ex04"]
    else:
        raw_ref = ck["spk_refs"][args.speaker]
    pref = ((raw_ref.float().to(device) - mu) / std).view(REF_PATCHES, PATCH_DIM)

    w_proc = AutoProcessor.from_pretrained(WHISPER_EVAL)
    w_mod = AutoModelForSpeechSeq2Seq.from_pretrained(WHISPER_EVAL, dtype=torch.float16).to(device).eval()

    def transcribe(wav24: np.ndarray) -> str:
        import librosa
        w16 = librosa.resample(wav24, orig_sr=MEL_SR, target_sr=16000)
        inp = w_proc(w16, sampling_rate=16000, return_tensors="pt").input_features.to(device=device, dtype=torch.float16)
        gen = w_mod.generate(inp, language="english", max_new_tokens=96)
        return w_proc.batch_decode(gen, skip_special_tokens=True)[0].strip()

    def synth_item(l0: torch.Tensor, l18: torch.Tensor, l23: torch.Tensor) -> tuple[np.ndarray, float, float]:
        t0 = time.perf_counter()
        ttfa = 0.0
        patches = []
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for p in model.synthesize_stream(l0, l18, l23, pref, steps=args.steps, cfg_scale=args.cfg, seed=0):
                if ttfa == 0.0:
                    ttfa = (time.perf_counter() - t0) * 1000.0
                patches.append(p)
        mel_n = torch.cat(patches, dim=0)
        mel = (mel_n * std + mu).transpose(0, 1).unsqueeze(0)
        wav = vocos.decode_mel(mel)[0].float().cpu().numpy()
        wav = 0.88 * np.tanh(wav / 0.88)
        return wav.astype(np.float32), ttfa, (time.perf_counter() - t0) * 1000.0

    # 1. Exact 30 OOD replies (from Phase 4 eval coda)
    man4 = json.loads((p4 / "manifest_4.json").read_text())
    coda_eval = torch.load(str(p4 / "coda_shards" / "coda_eval.pt"), map_location="cpu", weights_only=False)
    eval30 = [r for r in man4 if r["split"] == "eval"]
    ood_res = []
    for i, r in enumerate(eval30):
        cd = coda_eval[r["id"]]
        tids = cd["token_ids"].tolist() if "token_ids" in cd else ink_tok.encode(r["text"], add_special_tokens=False)
        l0 = emb_table[torch.tensor(tids, dtype=torch.long)].float().to(device)
        wav, ttfa, tot = synth_item(l0, cd["l18"].float().to(device), cd["l23"].float().to(device))
        hyp = transcribe(wav)
        w, rec = wer_and_recall(r["text"], hyp)
        ood_res.append({"id": r["id"], "ref": r["text"], "hyp": hyp, "wer": round(w, 4), "recall": round(rec, 4), "ttfa_ms": round(ttfa, 1)})
        if i < 12:
            sf.write(str(out_dir / f"{args.tag}_{r['id']}.wav"), wav, MEL_SR)

    emo_rows = [r for r in man4 if r["split"] == "eval_emo"]
    emo_res = []
    for r in emo_rows:
        if r["id"] not in coda_eval:
            continue
        cd = coda_eval[r["id"]]
        tids = cd["token_ids"].tolist() if "token_ids" in cd else ink_tok.encode(r["text"], add_special_tokens=False)
        l0 = emb_table[torch.tensor(tids, dtype=torch.long)].float().to(device)
        wav, ttfa, tot = synth_item(l0, cd["l18"].float().to(device), cd["l23"].float().to(device))
        hyp = transcribe(wav)
        w, rec = wer_and_recall(r["text"], hyp)
        emo_res.append({"id": r["id"], "style": r["style"], "ref": r["text"], "hyp": hyp, "wer": round(w, 4), "recall": round(rec, 4)})
        sf.write(str(out_dir / f"{args.tag}_emo_{r['style']}_{r['id']}.wav"), wav, MEL_SR)

    ood_wer = float(np.mean([x["wer"] for x in ood_res]))
    ood_rec = float(np.mean([x["recall"] for x in ood_res]))
    emo_wer = float(np.mean([x["wer"] for x in emo_res])) if emo_res else 0.0
    emo_rec = float(np.mean([x["recall"] for x in emo_res])) if emo_res else 0.0
    avg_ttfa = float(np.mean([x["ttfa_ms"] for x in ood_res]))

    rep = {
        "tag": args.tag,
        "ckpt": args.ckpt,
        "speaker": args.speaker,
        "cfg": args.cfg,
        "steps": args.steps,
        "ood30_wer": round(ood_wer, 4),
        "ood30_recall": round(ood_rec, 4),
        "emo8_wer": round(emo_wer, 4),
        "emo8_recall": round(emo_rec, 4),
        "avg_ttfa_ms": round(avg_ttfa, 1),
        "ood_samples": ood_res,
        "emo_samples": emo_res,
    }
    rp = p4b / f"report_{args.tag}.json"
    rp.write_text(json.dumps(rep, indent=2))
    print(
        f"[{args.tag}] OOD30 WER={ood_wer:.3f} recall={100*ood_rec:.1f}% | "
        f"EMO8 WER={emo_wer:.3f} recall={100*emo_rec:.1f}% | TTFA={avg_ttfa:.1f}ms -> {rp}",
        flush=True,
    )


if __name__ == "__main__":
    main()
