"""Dormant, env-gated Layer-5 (and Layer-0) extraction and patching hook for Inkling2LoopModel.

Supports BOTH:
  - Legacy sentinel-token mode (Phase 0)
  - Clean exact-span mode (Phase 1+): zero unused/special tokens, exact [start:end] slice matched by prompt_len.

Zero overhead when neither INKLING_L5_EXTRACT_DIR nor INKLING_L5_PATCH_FILE is set.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from vllm.models.inkling2.nvidia.ops.attn_res import attn_res

_EXTRACT_COUNTER = 0
_VERIFY_DONE = False
_QUEUE_MTIME: float = -1.0
_QUEUE_ITEMS: list[dict] = []
_QUEUE_POS: int = 0
_CODA_Q_MTIME: float = -1.0
_CODA_Q_ITEMS: list[dict] = []
_CODA_Q_POS: int = 0


def maybe_extract_coda(
    model,
    input_ids: torch.Tensor | None,
    l18_state: torch.Tensor | None,
    l23_out: torch.Tensor,
) -> None:
    """Dormant coda hidden-state extractor (L18 post-loop exit + L23 final RMSNormed output)."""
    global _CODA_Q_MTIME, _CODA_Q_ITEMS, _CODA_Q_POS

    out_dir_str = os.environ.get("INKLING_CODA_EXTRACT_DIR")
    q_file = os.environ.get("INKLING_CODA_QUEUE_FILE")
    if not out_dir_str or not q_file or input_ids is None or not os.path.exists(q_file):
        return
    st_mtime = os.path.getmtime(q_file)
    if st_mtime != _CODA_Q_MTIME:
        _CODA_Q_ITEMS = json.loads(Path(q_file).read_text())
        _CODA_Q_POS = 0
        _CODA_Q_MTIME = st_mtime
    if _CODA_Q_POS >= len(_CODA_Q_ITEMS):
        return
    meta = _CODA_Q_ITEMS[_CODA_Q_POS]
    if int(input_ids.shape[0]) != int(meta["prompt_len"]):
        return
    _CODA_Q_POS += 1
    s, e = int(meta["start"]), int(meta["end"])
    if e > s and _is_rank0():
        out_dir = Path(out_dir_str)
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "l23": l23_out[s:e].detach().cpu().to(torch.float16),
            "token_ids": input_ids[s:e].detach().cpu(),
        }
        if l18_state is not None:
            payload["l18"] = l18_state[s:e].detach().cpu().to(torch.float16)
        dst = out_dir / f"{meta['key']}.pt"
        tmp = out_dir / f"{meta['key']}.pt.tmp"
        torch.save(payload, str(tmp))
        os.replace(tmp, dst)


def _is_rank0() -> bool:
    return (not dist.is_initialized()) or (dist.get_rank() == 0)


def maybe_run_l5_hook(
    model,
    input_ids: torch.Tensor | None,
    stack: torch.Tensor,
    num_blocks: int,
    inputs: torch.Tensor,
) -> torch.Tensor:
    global _EXTRACT_COUNTER, _VERIFY_DONE, _QUEUE_MTIME, _QUEUE_ITEMS, _QUEUE_POS

    extract_dir = os.environ.get("INKLING_L5_EXTRACT_DIR")
    patch_file = os.environ.get("INKLING_L5_PATCH_FILE")
    if not extract_dir and not patch_file:
        return inputs
    if input_ids is None:
        return inputs

    core_start = model.loop_core.start
    seq_len = int(input_ids.shape[0])

    # --- Mode 1: Extract L5 (and L0) span ---
    if extract_dir:
        queue_file = os.environ.get("INKLING_L5_QUEUE_FILE")
        if queue_file and os.path.exists(queue_file):
            st_mtime = os.path.getmtime(queue_file)
            if st_mtime != _QUEUE_MTIME:
                _QUEUE_ITEMS = json.loads(Path(queue_file).read_text())
                _QUEUE_POS = 0
                _QUEUE_MTIME = st_mtime
            if _QUEUE_POS < len(_QUEUE_ITEMS):
                meta = _QUEUE_ITEMS[_QUEUE_POS]
                if seq_len == int(meta["prompt_len"]):
                    _QUEUE_POS += 1
                    s, e = int(meta["start"]), int(meta["end"])
                    if e > s and _is_rank0():
                        out_dir = Path(extract_dir)
                        out_dir.mkdir(parents=True, exist_ok=True)
                        l5 = stack[num_blocks][s:e].detach().cpu().to(torch.float16)
                        l0 = stack[0][s:e].detach().cpu().to(torch.float16)
                        toks = input_ids[s:e].detach().cpu()
                        dst = out_dir / f"{meta['key']}.pt"
                        tmp = out_dir / f"{meta['key']}.pt.tmp"
                        torch.save({"l5": l5, "l0": l0, "token_ids": toks}, str(tmp))
                        os.replace(tmp, dst)
            return inputs

        meta_file = os.environ.get("INKLING_L5_META_FILE")
        if meta_file:
            if os.path.exists(meta_file):
                meta = json.loads(Path(meta_file).read_text())
                if seq_len != int(meta["prompt_len"]):
                    return inputs
                s, e = int(meta["start"]), int(meta["end"])
                if e > s and _is_rank0():
                    out_dir = Path(extract_dir)
                    out_dir.mkdir(parents=True, exist_ok=True)
                    l5 = stack[num_blocks][s:e].detach().cpu().to(torch.float16)
                    l0 = stack[0][s:e].detach().cpu().to(torch.float16)
                    toks = input_ids[s:e].detach().cpu()
                    key = str(meta["key"])
                    dst = out_dir / f"{key}.pt"
                    tmp = out_dir / f"{key}.pt.tmp"
                    torch.save({"l5": l5, "l0": l0, "token_ids": toks}, str(tmp))
                    os.replace(tmp, dst)
                return inputs
            # If meta_file is configured but currently absent, allow falling through to patch_file!
        else:
            # Legacy sentinel mode (Phase 0)
            start_id = int(os.environ.get("INKLING_L5_START_ID", "200011"))
            end_id = int(os.environ.get("INKLING_L5_END_ID", "200012"))
            starts = torch.nonzero(input_ids == start_id, as_tuple=False).flatten()
            ends = torch.nonzero(input_ids == end_id, as_tuple=False).flatten()
            if starts.numel() > 0 and ends.numel() > 0:
                s = int(starts[0].item()) + 1
                e = int(ends[0].item())
                if e > s and _is_rank0():
                    out_dir = Path(extract_dir)
                    out_dir.mkdir(parents=True, exist_ok=True)
                    l5 = stack[num_blocks][s:e].detach().cpu().to(torch.float16)
                    l0 = stack[0][s:e].detach().cpu().to(torch.float16)
                    toks = input_ids[s:e].detach().cpu()
                    key_file = os.environ.get("INKLING_L5_KEY_FILE")
                    key = Path(key_file).read_text().strip() if (key_file and os.path.exists(key_file)) else f"{_EXTRACT_COUNTER:05d}"
                    _EXTRACT_COUNTER += 1
                    dst = out_dir / f"{key}.pt"
                    tmp = out_dir / f"{key}.pt.tmp"
                    torch.save({"l5": l5, "l0": l0, "token_ids": toks}, str(tmp))
                    os.replace(tmp, dst)
            return inputs

    # --- Mode 2: Patch L5 (and optionally L0) ---
    if patch_file and os.path.exists(patch_file):
        payload = torch.load(patch_file, map_location="cpu", weights_only=False)

        if "start" in payload and "end" in payload:
            # Clean exact-span mode (Phase 1+)
            expected_len = int(payload["prompt_len"])
            if seq_len != expected_len:
                return inputs
            s, e = int(payload["start"]), int(payload["end"])
            n_slots = e - s
            l5_vec = payload["l5"]
            if l5_vec.shape[0] != n_slots:
                raise RuntimeError(f"Span mismatch: end-start={n_slots} vs l5={l5_vec.shape[0]}")

            if os.environ.get("INKLING_L5_VERIFY_NOOP") == "1" and not _VERIFY_DONE:
                _VERIFY_DONE = True
                recomp = _recompute_pass0_inputs(model, stack, num_blocks, core_start)
                diff = (recomp.float() - inputs.float()).abs().max().item()
                if _is_rank0():
                    print(f"[L5_HOOK] attn_res noop max_abs_diff = {diff:.6e}, shape={tuple(recomp.shape)}")

            stack[num_blocks][s:e] = l5_vec.to(device=stack.device, dtype=stack.dtype)
            if payload.get("patch_l0") and payload.get("l0") is not None:
                l0_vec = payload["l0"]
                if l0_vec.shape[0] == 1:
                    l0_vec = l0_vec.expand(n_slots, -1)
                stack[0][s:e] = l0_vec.to(device=stack.device, dtype=stack.dtype)
            return _recompute_pass0_inputs(model, stack, num_blocks, core_start)

        # Legacy sentinel-slot mode (Phase 0)
        slot_id = int(os.environ.get("INKLING_L5_SLOT_ID", "200013"))
        mask = input_ids == slot_id
        n_slots = int(mask.sum().item())
        if n_slots == 0:
            return inputs

        if os.environ.get("INKLING_L5_VERIFY_NOOP") == "1" and not _VERIFY_DONE:
            _VERIFY_DONE = True
            recomp = _recompute_pass0_inputs(model, stack, num_blocks, core_start)
            diff = (recomp.float() - inputs.float()).abs().max().item()
            if _is_rank0():
                print(f"[L5_HOOK] attn_res noop max_abs_diff = {diff:.6e}, shape={tuple(recomp.shape)}")

        l5_vec = payload["l5"]
        if l5_vec.shape[0] != n_slots:
            raise RuntimeError(f"L5 patch slot mismatch: prompt has {n_slots}, patch has {l5_vec.shape[0]}")
        stack[num_blocks][mask] = l5_vec.to(device=stack.device, dtype=stack.dtype)
        if payload.get("patch_l0") and payload.get("l0") is not None:
            l0_vec = payload["l0"]
            if l0_vec.shape[0] == 1:
                l0_vec = l0_vec.expand(n_slots, -1)
            stack[0][mask] = l0_vec.to(device=stack.device, dtype=stack.dtype)
        return _recompute_pass0_inputs(model, stack, num_blocks, core_start)

    return inputs


def _recompute_pass0_inputs(model, stack: torch.Tensor, num_blocks: int, core_start: int) -> torch.Tensor:
    query = model.attn_res.attn_queries[core_start - 1]
    norm = model.layers[core_start].attn_norm
    return attn_res(
        stack[:num_blocks],
        stack[num_blocks],
        None,
        query,
        norm.weight,
        norm.eps,
        bool(getattr(model.config, "attn_res_normalize_values", True)),
    )
