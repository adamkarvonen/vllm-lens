"""Standalone reproduction of a vllm-lens steering bug on fused-residual models.

Self-contained: only library imports (torch, transformers, vllm, vllm-lens) and
a public model download. No LoRA, no datasets, no project code. One GPU.

THE BUG
-------
vLLM decoder layers for fused-residual architectures (Qwen3, Gemma-3, Llama,
...) return a tuple ``(hidden_states, residual)`` whose sum is the true residual
stream. vllm-lens's worker hook *captures* the correct sum but *steers* (and
``norm_match``-scales) against only ``hidden_states`` — the MLP-delta half. So
with ``norm_match=True`` the injected vector is scaled to the small MLP-delta
norm instead of the full residual-stream norm.

THE INVARIANT
-------------
``norm_match=True`` promises the added vector has magnitude
``||residual_stream|| * scale``. So if we capture the residual ``R`` at a
position, apply a unit steering vector there with a known ``scale``, and capture
the steered residual ``R'``::

    ||R' - R|| / ||R||  ==  scale

This script applies that *same* operation two ways:

  1. HuggingFace, hand-coded (the reference for what norm_match should do)
     -> ratio == scale   (positive control; always passes)
  2. vllm-lens SteeringVector(norm_match=True)
     -> on vllm-lens main : ratio == scale * ||hidden_states|| / ||R||  (too small) -> FAILS
     -> with the fix       : ratio == scale                                          -> PASSES

So HF gets the invariant right and vllm-lens (unpatched) does not.

  python reproduce_vllm_lens_steering_norm_bug.py --model qwen3_0.6b
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

import torch

PROMPT = "The quick brown fox jumps over the lazy dog, and then it ran away."

MODELS = {
    "qwen3_0.6b": "Qwen/Qwen3-0.6B",
    "qwen3_8b": "Qwen/Qwen3-8B",
    "gemma3_27b": "google/gemma-3-27b-it",
}


def get_decoder_layers(model):
    """Find the decoder ModuleList across HF architectures."""
    m = model
    for path in (
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
    ):
        obj = m
        ok = True
        for attr in path:
            if not hasattr(obj, attr):
                ok = False
                break
            obj = getattr(obj, attr)
        if ok:
            return obj
    raise AttributeError(f"could not find decoder layers on {type(model).__name__}")


def hf_reference(model_name: str, layer: int, scale: float, seed: int):
    """Hand-coded norm_match steering in HF. Returns (ratio, unit_vector)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16, device_map={"": torch.device("cuda")},
        attn_implementation="eager",
    )
    model.eval()
    ids = tok(PROMPT, return_tensors="pt").input_ids.to(model.device)
    pos = ids.shape[1] - 1
    target = get_decoder_layers(model)[layer]

    def resid_of(out):
        return (out[0] if isinstance(out, tuple) else out)

    # Clean capture: R = residual stream at (layer, pos). HF decoder layers are
    # not fused, so output[0] is the full residual.
    grabbed = {}
    h = target.register_forward_hook(
        lambda m, i, o: grabbed.__setitem__("R", resid_of(o)[0, pos, :].detach().float().clone())
    )
    with torch.no_grad():
        model(ids)
    h.remove()
    R = grabbed["R"]

    g = torch.Generator().manual_seed(seed)
    unit = torch.randn(R.shape[-1], generator=g)
    unit = unit / unit.norm()

    # Steered: add unit * ||R_pos|| * scale to the residual at (layer, pos).
    grabbed2 = {}

    def steer_hook(m, i, o):
        t = resid_of(o)
        resid = t[0, pos, :]
        add = (unit.to(t.dtype).to(t.device) * resid.float().norm() * scale).to(t.dtype)
        t[0, pos, :] = resid + add
        grabbed2["Rp"] = t[0, pos, :].detach().float().clone()
        return o

    h = target.register_forward_hook(steer_hook)
    with torch.no_grad():
        model(ids)
    h.remove()
    Rp = grabbed2["Rp"]

    ratio = (Rp - R).norm().item() / R.norm().item()

    del model
    torch.cuda.empty_cache()
    return ratio, unit


def vllm_under_test(model_name: str, layer: int, scale: float, unit: torch.Tensor,
                    gpu_mem_util: float):
    """Same operation via vllm-lens SteeringVector(norm_match=True). Returns ratio."""
    from vllm import LLM, SamplingParams
    from vllm_lens import SteeringVector

    llm = LLM(model=model_name, enforce_eager=True,
              gpu_memory_utilization=gpu_mem_util, max_model_len=64)
    tok = llm.get_tokenizer()
    ids = tok.encode(PROMPT)
    pos = len(ids) - 1

    o1 = llm.generate(
        {"prompt_token_ids": ids},
        SamplingParams(temperature=0.0, max_tokens=1,
                       extra_args={"output_residual_stream": [layer]}),
    )[0]
    R = o1.activations["residual_stream"][0, pos, :].float()

    sv = SteeringVector(
        activations=unit.reshape(1, 1, -1),  # (n_layers=1, n_pos=1, d)
        layer_indices=[layer], scale=scale, norm_match=True, position_indices=[pos],
    )
    o2 = llm.generate(
        {"prompt_token_ids": ids},
        SamplingParams(temperature=0.0, max_tokens=1,
                       extra_args={"output_residual_stream": [layer],
                                   "apply_steering_vectors": [sv]}),
    )[0]
    Rp = o2.activations["residual_stream"][0, pos, :].float()
    return (Rp - R).norm().item() / R.norm().item()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3_0.6b", choices=list(MODELS))
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--scale", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-mem-util", type=float, default=0.4)
    ap.add_argument("--rel-tol", type=float, default=0.05)
    args = ap.parse_args()
    model_name = MODELS[args.model]

    # 1) HF reference (positive control). Frees the model before vLLM loads.
    ratio_hf, unit = hf_reference(model_name, args.layer, args.scale, args.seed)
    # 2) vllm-lens under test.
    ratio_vllm = vllm_under_test(model_name, args.layer, args.scale, unit, args.gpu_mem_util)

    tol = args.rel_tol * args.scale
    print("=" * 70)
    print(f"model={model_name}  layer={args.layer}  scale={args.scale}")
    print(f"HF   ||R'-R||/||R|| = {ratio_hf:.4f}   (norm_match reference)")
    print(f"vLLM ||R'-R||/||R|| = {ratio_vllm:.4f}   (vllm-lens SteeringVector)")
    print(f"both should equal scale = {args.scale}")
    print("=" * 70)

    assert abs(ratio_hf - args.scale) <= tol, (
        f"HF positive control unexpectedly failed: {ratio_hf:.4f} != {args.scale}"
    )
    print(f"HF positive control OK (ratio {ratio_hf:.4f} ~= scale).")
    assert abs(ratio_vllm - args.scale) <= tol, (
        f"FAIL: vllm-lens norm_match ratio {ratio_vllm:.4f} != scale {args.scale} "
        f"(ratio/scale = {ratio_vllm / args.scale:.3f}). On a fused-residual model "
        f"steering scales to ||hidden_states|| (output[0]) instead of the full "
        f"residual ||output[0]+output[1]||. HF gets the same operation right."
    )
    print(f"PASS: vllm-lens matches HF (ratio {ratio_vllm:.4f} ~= scale {args.scale}).")


if __name__ == "__main__":
    main()
