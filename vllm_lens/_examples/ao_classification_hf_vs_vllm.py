"""Single-file HF vs vllm-lens activation-oracle classification comparison.

Self-contained: only library imports (torch, transformers, peft, huggingface_hub,
vllm, vllm-lens) + the shipped data file ``data/ag_news_100.json``. No project
code. Demonstrates that vllm-lens reproduces the HuggingFace activation-oracle
result on a real binary (Yes/No) classification task — and, on a fused-residual
model, that the ``norm_match`` steering bug breaks it (low HF agreement) until
fixed (full agreement).

Activation oracle, briefly: capture the residual stream over a context, inject
those activations (as a norm-matched steering vector) into a short "verbalizer"
prompt run under a verbalizer LoRA, and read the model's Yes/No answer. Here HF
and vllm-lens each run the FULL pipeline independently (each captures + steers +
greedy-generates); only the input examples are shared.

Phases run sequentially in one process (HF, free GPU, then vLLM), so a 27B model
fits on a single GPU.

  # HF reference (patch-independent) — writes results/hf_<model>.json
  python ao_classification_hf_vs_vllm.py --model qwen3_8b --phase hf
  # vLLM (run once on unpatched vllm-lens, once on patched) — compares to HF
  python ao_classification_hf_vs_vllm.py --model qwen3_8b --phase vllm
  # or both in one go
  python ao_classification_hf_vs_vllm.py --model qwen3_8b --phase both
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

import torch

HERE = Path(__file__).parent
DATA = HERE / "data" / "ag_news_100.json"
RESULTS = HERE / "results"

MODELS = {
    "qwen3_8b": {
        "model_name": "Qwen/Qwen3-8B",
        "lora_path": "adamkarvonen/checkpoints_latentqa_cls_past_lens_addition_Qwen3-8B",
    },
    "gemma3_27b": {
        "model_name": "google/gemma-3-27b-it",
        "lora_path": "adamkarvonen/checkpoints_latentqa_cls_past_lens_gemma-3-27b-it",
    },
}

WINDOW = 10          # capture the last WINDOW context tokens
MAX_NEW_TOKENS = 10  # greedy; we read the first Yes/No word
AGREEMENT_THRESHOLD = 0.95


# --------------------------------------------------------------------------
# Shared helpers (no framework-specific deps)
# --------------------------------------------------------------------------
def load_ao_config(lora_path: str) -> dict:
    from huggingface_hub import hf_hub_download
    path = (os.path.join(lora_path, "ao_config.json") if os.path.isdir(lora_path)
            else hf_hub_download(repo_id=lora_path, filename="ao_config.json"))
    with open(path) as f:
        return json.load(f)


def resolve_config(key: str) -> dict:
    base = MODELS[key]
    ao = load_ao_config(base["lora_path"])
    combos = ao["act_layer_combinations"]
    middle = combos[len(combos) // 2]
    assert len(middle) == 1, middle
    return {
        "key": key, "model_name": base["model_name"], "lora_path": base["lora_path"],
        "capture_layer": middle[0], "hook_layer": ao["hook_onto_layer"],
        "coeff": ao["steering_coefficient"], "special_token": ao["special_token"],
        "prefix_template": ao["prefix_template"],
    }


def parse_yes_no(text: str) -> str | None:
    t = text.strip().lower()
    return "Yes" if t.startswith("yes") else "No" if t.startswith("no") else None


def get_decoder_layers(model):
    m = model
    for path in (("model", "layers"), ("model", "language_model", "layers"),
                 ("language_model", "model", "layers"), ("language_model", "layers")):
        obj, ok = m, True
        for attr in path:
            if not hasattr(obj, attr):
                ok = False
                break
            obj = getattr(obj, attr)
        if ok:
            return obj
    raise AttributeError(f"no decoder layers on {type(model).__name__}")


def tokenize_context(tokenizer, context: str) -> list[int]:
    s = tokenizer.apply_chat_template([{"role": "user", "content": context}], tokenize=False)
    return tokenizer(s, add_special_tokens=False)["input_ids"]


def build_ao_prompt(tokenizer, cfg: dict, num_positions: int, question: str):
    template = cfg["prefix_template"].replace(
        "{special_token} * {num_positions}", "{special_tokens}").replace("\\n", "\n")
    prefix = template.format(special_tokens=cfg["special_token"] * num_positions,
                             layer=cfg["capture_layer"])
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prefix + question}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tokenizer.encode(text, add_special_tokens=True)
    sid = tokenizer.encode(cfg["special_token"], add_special_tokens=False)
    assert len(sid) == 1, sid
    start = ids.index(sid[0])
    return ids, list(range(start, start + num_positions))


def load_records(max_examples: int | None) -> list[dict]:
    recs = json.loads(DATA.read_text())["records"]
    return recs[:max_examples] if max_examples else recs


# --------------------------------------------------------------------------
# HF phase
# --------------------------------------------------------------------------
def run_hf(cfg: dict, records: list[dict]) -> list[dict]:
    import gc
    from transformers import AutoModelForCausalLM, AutoTokenizer

    BATCH = 100  # AG-News contexts are short; one batch covers the whole set

    tok = AutoTokenizer.from_pretrained(cfg["model_name"])
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"], dtype=torch.bfloat16,
        device_map={"": torch.device("cuda")}, attn_implementation="eager").eval()
    layers = get_decoder_layers(model)

    ctx_ids_list = [tokenize_context(tok, r["activation_prompt"]) for r in records]

    # Pass 1: batched capture of base residual windows (no LoRA active). Use the
    # attention mask to take the last WINDOW *real* tokens (left-padded batch).
    windows: list[torch.Tensor] = []
    for s in range(0, len(ctx_ids_list), BATCH):
        chunk = ctx_ids_list[s:s + BATCH]
        enc = tok.pad({"input_ids": chunk}, return_tensors="pt").to(model.device)
        grab = {}
        h = layers[cfg["capture_layer"]].register_forward_hook(
            lambda m, i, o: grab.__setitem__("r", (o[0] if isinstance(o, tuple) else o).detach()))
        with torch.no_grad():
            model(**enc)
        h.remove()
        resid = grab["r"]  # (B, L, d)
        for b in range(len(chunk)):
            real = resid[b][enc["attention_mask"][b].bool()]
            windows.append(real[-WINDOW:, :].float().clone())

    ao = [build_ao_prompt(tok, cfg, w.shape[0], r["classification_prompt"])
          for w, r in zip(windows, records)]
    ao_ids_list = [a[0] for a in ao]
    inj_list = [a[1] for a in ao]

    model.load_adapter(cfg["lora_path"], adapter_name="ao")
    model.set_adapter("ao")
    hook_layer = layers[cfg["hook_layer"]]

    # Pass 2: batched steered generation. Left-padding shifts each item's
    # injection positions by (padded_len - prompt_len).
    out = []
    for s in range(0, len(ao_ids_list), BATCH):
        ids_chunk = ao_ids_list[s:s + BATCH]
        inj_chunk = inj_list[s:s + BATCH]
        win_chunk = windows[s:s + BATCH]
        rec_chunk = records[s:s + BATCH]
        enc = tok.pad({"input_ids": ids_chunk}, return_tensors="pt").to(model.device)
        L = enc["input_ids"].shape[1]
        offsets = [L - len(ids) for ids in ids_chunk]
        normed = [torch.nn.functional.normalize(w, dim=-1).to(model.device) for w in win_chunk]

        def steer(m, i, o, normed=normed, inj_chunk=inj_chunk, offsets=offsets):
            t = o[0] if isinstance(o, tuple) else o  # (B, L, d)
            if t.shape[1] <= 1:
                return o
            for b in range(t.shape[0]):
                for k, pos in enumerate(inj_chunk[b]):
                    p = pos + offsets[b]
                    resid = t[b, p, :]
                    add = (normed[b][k].to(t.dtype) * resid.float().norm() * cfg["coeff"]).to(t.dtype)
                    t[b, p, :] = resid + add
            return o

        hk = hook_layer.register_forward_hook(steer)
        with torch.no_grad():
            gen = model.generate(**enc, do_sample=False, max_new_tokens=MAX_NEW_TOKENS)
        hk.remove()
        for b in range(len(ids_chunk)):
            text = tok.decode(gen[b, L:], skip_special_tokens=True)
            r = rec_chunk[b]
            out.append({"hf_response": text, "hf_answer": parse_yes_no(text),
                        "target_output": r["target_response"], "ds_label": r["ds_label"],
                        "context_input_ids": ctx_ids_list[s + b],
                        "classification_prompt": r["classification_prompt"]})

    # Free the HF model fully before vLLM loads in the same process. del model
    # alone is not enough: layers/hook_layer hold submodule references that keep
    # it alive. Drop them all, gc, then empty the CUDA cache.
    del model, layers, hook_layer, windows
    gc.collect()
    torch.cuda.empty_cache()
    return out


# --------------------------------------------------------------------------
# vLLM (vllm-lens) phase
# --------------------------------------------------------------------------
def run_vllm(cfg: dict, hf_results: list[dict]) -> dict:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from vllm_lens import SteeringVector

    max_ctx = max(len(h["context_input_ids"]) for h in hf_results) + 64
    llm = LLM(model=cfg["model_name"], enable_lora=True, max_lora_rank=64,
              max_model_len=max_ctx, gpu_memory_utilization=0.9)
    tok = llm.get_tokenizer()
    lora = LoRARequest("ao", 1, cfg["lora_path"])

    # Capture all contexts in one batched generate call (vLLM batches internally).
    caps = llm.generate(
        [{"prompt_token_ids": h["context_input_ids"]} for h in hf_results],
        SamplingParams(temperature=0.0, max_tokens=1,
                       extra_args={"output_residual_stream": [cfg["capture_layer"]]}))

    # Build one steered query per example (each with its own SteeringVector) and
    # submit them all in one batched call.
    prompts, params = [], []
    for h, cap in zip(hf_results, caps):
        window = cap.activations["residual_stream"][0][-WINDOW:, :].contiguous()
        ao_ids, inj = build_ao_prompt(tok, cfg, window.shape[0], h["classification_prompt"])
        sv = SteeringVector(activations=window.unsqueeze(0), layer_indices=[cfg["hook_layer"]],
                            scale=cfg["coeff"], norm_match=True, position_indices=inj)
        prompts.append({"prompt_token_ids": ao_ids})
        params.append(SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS,
                                     extra_args={"apply_steering_vectors": [sv]}))
    gens = llm.generate(prompts, params, lora_request=lora)

    n_agree = n_correct = n_unparsed = 0
    per = []
    for i, (h, gen) in enumerate(zip(hf_results, gens)):
        ans = parse_yes_no(gen.outputs[0].text)
        n_unparsed += ans is None
        n_correct += ans == h["target_output"]
        n_agree += ans == h["hf_answer"]
        per.append({"idx": i, "hf": h["hf_answer"], "vllm": ans, "gold": h["target_output"]})

    n = len(hf_results)
    return {"n": n, "n_agree": n_agree, "agreement": n_agree / n,
            "n_vllm_correct": n_correct, "n_unparsed": n_unparsed, "per_example": per}


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--phase", default="both", choices=["hf", "vllm", "both"])
    ap.add_argument("--max-examples", type=int, default=None)
    args = ap.parse_args()
    cfg = resolve_config(args.model)
    print(f"config: {cfg}")
    RESULTS.mkdir(exist_ok=True)
    hf_path = RESULTS / f"hf_{args.model}.json"

    if args.phase in ("hf", "both"):
        if hf_path.exists():
            # Idempotent: HF results are patch-independent, so reuse them. This
            # also means a vLLM crash can be retried without re-running HF (and
            # the retry runs vLLM in a fresh process with the full GPU free).
            print(f"HF fixture already present, skipping HF phase -> {hf_path}")
        else:
            records = load_records(args.max_examples)
            hf_results = run_hf(cfg, records)
            hf_path.write_text(json.dumps({"config": cfg, "results": hf_results}))
            acc = sum(r["hf_answer"] == r["target_output"] for r in hf_results)
            print(f"HF AO accuracy: {acc}/{len(hf_results)} -> {hf_path}")

    if args.phase in ("vllm", "both"):
        hf_results = json.loads(hf_path.read_text())["results"]
        comp = run_vllm(cfg, hf_results)
        patched = "norm_ref" in (HERE.parent / "_worker_ext.py").read_text()
        comp["vllm_lens_patched"] = patched
        out = RESULTS / f"comparison_{args.model}_{'patched' if patched else 'unpatched'}.json"
        out.write_text(json.dumps(comp, indent=2))
        print(f"\nvllm-lens patched={patched}")
        print(f"HF vs vLLM agreement: {comp['n_agree']}/{comp['n']} = {comp['agreement']:.3f}")
        print(f"vLLM AO accuracy:     {comp['n_vllm_correct']}/{comp['n']}")
        print(f"unparsed: {comp['n_unparsed']}  -> {out}")
        assert comp["agreement"] >= AGREEMENT_THRESHOLD or not patched, (
            f"patched vllm-lens should agree with HF >= {AGREEMENT_THRESHOLD}, "
            f"got {comp['agreement']:.3f}")


if __name__ == "__main__":
    main()
