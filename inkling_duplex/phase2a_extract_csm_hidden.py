"""Track 2a: Extract Sesame CSM-1B backbone hidden states at layers [0, 4, 6, 8, 12, 16] on GPU 2 (4060 Ti)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoProcessor, CsmForConditionalGeneration

CSM_ID = "unsloth/csm-1b"
LAYERS = (0, 4, 6, 8, 12, 16)


@torch.inference_mode()
def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "data" / "phase2a"
    manifest_path = out_dir / "shared_texts.json"
    # Wait briefly if phase2a_extract_inkling_coda is writing shared_texts.json
    for _ in range(30):
        if manifest_path.exists():
            break
        time.sleep(0.5)
    rows = json.loads(manifest_path.read_text())
    print(f"Extracting CSM-1B hidden states at layers {LAYERS} for {len(rows)} texts...", flush=True)

    device = torch.device("cuda")
    proc = AutoProcessor.from_pretrained(CSM_ID)
    model = CsmForConditionalGeneration.from_pretrained(CSM_ID, dtype=torch.bfloat16).to(device).eval()

    # Verify exact prefix/suffix tokens around reply text: `<|begin_of_text|>[0]{TEXT}<|end_of_text|>`
    tok = proc.tokenizer
    pre_ids = tok.encode("<|begin_of_text|>[0]", add_special_tokens=False)
    suf_ids = tok.encode("<|end_of_text|>", add_special_tokens=False)
    print(f"CSM prefix ids={pre_ids} ({tok.decode(pre_ids)!r}), suffix={suf_ids}", flush=True)

    csm_data: dict[str, dict] = {}
    for idx, row in enumerate(rows):
        body_ids = tok.encode(row["text"], add_special_tokens=False)
        full_ids = pre_ids + body_ids + suf_ids
        s, e = len(pre_ids), len(pre_ids) + len(body_ids)
        inp = torch.tensor([full_ids], dtype=torch.long, device=device)
        embeds = model.embed_text_tokens(inp)
        # CsmBackboneModel takes inputs_embeds!
        out = model.backbone_model(inputs_embeds=embeds, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states  # tuple of 17 tensors (layer 0 = inputs_embeds .. layer 16 = final)
        entry = {"token_ids": torch.tensor(body_ids, dtype=torch.int32)}
        for li in LAYERS:
            entry[f"h{li}"] = hs[li][0, s:e].detach().cpu().to(torch.float16)
        csm_data[row["id"]] = entry
        if (idx + 1) % 400 == 0 or (idx + 1) == len(rows):
            print(f"  CSM extracted {idx + 1}/{len(rows)} ({time.time()-t0:.1f}s)", flush=True)

    dst = out_dir / "csm_hidden.pt"
    tmp = dst.with_suffix(".pt.tmp")
    torch.save({"layers": list(LAYERS), "pre_ids": pre_ids, "suf_ids": suf_ids, "data": csm_data}, str(tmp))
    os.replace(tmp, dst)
    print(f"Saved CSM hidden states to {dst} ({dst.stat().st_size / 1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
