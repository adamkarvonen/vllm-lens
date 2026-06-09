# Draft PR — fix `norm_match` steering on fused-residual models

> Paste into the GitHub PR description.

---

**Title:** Fix `norm_match` steering on fused-residual models for Activation Oracle steering

## Impact / motivation

This was found while reproducing the Activation Oracles eval through vllm-lens. With
`norm_match=True`, the steering vector should be scaled so the injected
magnitude equals `‖residual_stream‖ · scale`. On fused-residual architectures
(Qwen2/Qwen3, Gemma-3, Llama, …) it was instead scaled to the norm of only the
MLP-delta half of the residual tuple (0.49× the full
residual norm on Qwen3-0.6B), so steering was systematically
under-applied.

On a simple AG News classification eval this caused significant mismatch with the HF reference score and decreased accuracy from 83% to 51% (random chance) on Gemma-3-27B-IT.

| model | HF↔vLLM agreement, main | HF↔vLLM agreement, fixed |
|---|---|---|
| Qwen3-8B    | 85/100 (vLLM acc 72) | **100/100** (vLLM acc 79, = HF) |
| Gemma-3-27B | 44/100 (vLLM acc 51) | **100/100** (vLLM acc 83, = HF) |

To reproduce this, I have a python script [here](). Feel free to incorporate as an end-to-end test if desired.

## How to reproduce / verify

There is a minimal standalone reproduction [here]()
that contrasts a hand-coded HuggingFace `norm_match`
against vllm-lens: `vllm_lens/_examples/steering_norm_match_repro.py`. It asserts
the self-consistency property `‖R' − R‖ / ‖R‖ == scale`, where `R`/`R'` are the
residual stream before/after steering. Verified on Qwen3-0.6B, `scale=4.0`:

```
                 ‖R'-R‖/‖R‖     (target = scale = 4.0)
HF reference        3.997          ✓ both before and after
vllm-lens (main)    1.94           ✗  (= 0.485·scale)
vllm-lens (fixed)   4.00           ✓
```

Feel free to use the fix I've been using or develop your own. I'm not sure about adding a `norm_ref` variable as the best fix here but it works for my use case.

The repro/eval scripts linked above are here for your reference — I've intentionally left them out of the repo rather than adding them as tests. Use or adapt them if you'd like. The only test this PR adds is the lightweight `test_steering.py` case below.

Claude details below:

## Summary

`apply_steering_vectors` with `norm_match=True` on fused-residual models scales
the steering vector to `‖output[0]‖` (the MLP-output / block-delta half of the
fused residual tuple) instead of `‖output[0] + output[1]‖` (the true residual
stream). The injected magnitude is therefore
`scale · ‖output[0]‖ / ‖residual‖` instead of `scale`.

## Root cause

These models' decoder layers return a tuple `(hidden_states, residual)`, and the
true residual stream is `hidden_states + residual`. The **capture** path already
accounts for this:

```python
# capture — correct
hidden_states = capture_src[0] + capture_src[1]
```

but the **steering** path computed the `norm_match` reference from only
`output[0]`:

```python
# steering — reference is only the hidden_states (MLP-delta) half
target = modified_output[0]
v = norm_match(target[rel], v)   # scales to ‖output[0]‖, not ‖full residual‖
```

Adding to `output[0]` is correct (the sum propagates into the next layer's fused
add) — only the `norm_match` *reference* was wrong.

## Fix

Reference the full residual stream for `norm_match` while still adding to
`output[0]`:

```python
norm_ref = output[0] + output[1] if output[1] is not None else output[0]
...
v = norm_match(norm_ref[rel], v)
```

The add stays surgical — only the steered token slices of `output[0]` are
modified, so unsteered positions remain byte-identical. Plain-tensor (non-fused)
layers set `norm_ref = target`, so their behavior is unchanged.

This threads a `norm_ref` tensor through `_apply_steering`. On fused models the
add-target and the norm reference are genuinely two different tensors, so both
have to reach the `norm_match` call site — happy to restructure if you'd prefer
a different shape.

## Test

Adds `TestSteering::test_norm_match_scales_to_residual_stream` to
`tests/test_steering.py` (existing fixtures/helpers; runs on the conftest model
`Qwen/Qwen2.5-0.5B-Instruct`, which is fused-residual). It captures the residual
`R` before steering and `R'` after, and asserts `‖R' − R‖ / ‖R‖ == scale`.

- **Before the fix:** ratio ≈ `1.71` for `scale=4.0` → fails.
- **After the fix:** ratio ≈ `4.00` → passes.

## Notes

- Also corrects the `SteeringVector.norm_match` docstring, which claimed it
  rescales the hidden state to *preserve* the original per-token L2 norm. It
  doesn't — it scales the *added* vector to the residual norm (×`scale`) and
  adds it, so the final norm grows. The docstring now matches the
  implementation.
