# Draft PR — honor a layer subset for activation capture over the OpenAI HTTP API

> Paste into the GitHub PR description.

---

**Title:** Return single layer of activations over HTTP

## Impact / motivation

When capturing activations through the **OpenAI-compatible HTTP server**, a
layer subset can only be passed as a `vllm_xargs` value, and those must be
scalars — so the layer list is sent JSON-encoded as a string (e.g. `"[31]"`).

The worker's per-layer capture filter only recognizes an actual `list`, so a
string falls through to the "capture **every** layer" path. The captured
activations are then returned base64-encoded inside the JSON completion
response, so capturing all layers makes that response far larger than intended, and
on longer sequences (>1k tokens from what I remember) large enough that it fails to transmit. It is likely also slower to serialize/transfer,though I didn't measure that.

It's possible that I was mistaken on how to request only a single layer's activations, in which case ignore this (or add documentation).

Claude details below:

## How to reproduce / verify

Against a running vllm-lens OpenAI server, request a single layer via
`extra_body`:

```python
resp = client.completions.create(
    model=..., prompt=..., max_tokens=8,
    extra_body={"vllm_xargs": {"output_residual_stream": "[31]"}},  # one layer
)
# Inspect the returned activations' layer dimension.
# main:  n_layers == num_hidden_layers   (all layers captured)
# fixed: n_layers == 1                    (only layer 31)
```

The response payload shrinks by roughly the corresponding factor once only the
requested layers are captured.

## Summary

`output_residual_stream` selects which layers to capture: a `list` captures
exactly those layers; a bare truthy scalar (`True`/int) captures all layers.
Over the OpenAI API the list arrives as a JSON string, fails the `isinstance(_,
list)` check, and so triggers the all-layers path.

## Root cause

Hooks are registered on every decoder layer (`_worker_ext.py`), and the
per-request capture filter is the only thing that narrows it down:

```python
output_residual_stream = extra.get("output_residual_stream")
if isinstance(output_residual_stream, list) and layer_idx not in output_residual_stream:
    continue   # only reached when it's actually a list
```

Over HTTP `output_residual_stream` is the string `"[31]"`, so the `isinstance`
guard is False and no layer is ever skipped → all layers captured.

## Fix

Decode the JSON-encoded value in the plugin before the worker sees it, mirroring
the existing `apply_steering_vectors` string-decode right below it:

```python
# vllm_xargs values are scalars over the OpenAI API, so a layer list arrives
# JSON-encoded. Decode in place so the worker's per-layer filter selects exactly
# those layers. A bare int/True still means "all layers".
if isinstance(extra.get("output_residual_stream"), str):
    extra["output_residual_stream"] = json.loads(extra["output_residual_stream"])
```

In-process callers (who pass a real list) are unaffected.

## Notes / open question

- This branch currently has no automated test for the HTTP path. If you'd like
  one, the natural assertion is the repro above: over the OpenAI server, request
  layer `[k]` and assert the returned activations have a single-layer dimension
  rather than `num_hidden_layers`. Happy to add it.
