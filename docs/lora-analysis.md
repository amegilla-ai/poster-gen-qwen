# LoRA Analysis - Qwen3.5-35B-A3B on MoE Architecture

## Context

Two LoRA adapters trained for the poster generation pipeline:
- **lora1_design** (`image-prompt`) - image prompt + palette generation
- **lora2_layout** (`layout`) - bbox, alignment, rotation, layout type

Both trained on Qwen3.5-35B-A3B-FP8 using standard PEFT (`get_peft_model`) with
`target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]`.
~1134 training examples, 3 epochs, loss 0.1, lora_r=16.

---

## Investigation: Is the LoRA doing anything?

### Test 1 - Compare script with wrong schema

Initial compare script used a custom system prompt and schema (bounding_box as object with
x/y/width/height, font_size, geometric_notes etc). Neither model was trained on this format.
Both produced identical outputs - but this was meaningless because the prompt was out of
distribution for both.

### Test 2 - Compare script with real pipeline prompt

Updated `tools/compare_lora.py` to use the actual `prompts/2_layout_prompt.txt` system prompt
and the real input format (`bbox` as `[x0,y0,x1,y1]` array).

**temperature=0.0 (greedy):** outputs identical.

**temperature=0.7 (3 runs):**

```
Run   Model           Bboxes
----------------------------------------------------------------------
0     lora            [(0, [100,100,900,250]), (1, [100,280,900,420]), (2, [100,480,900,750]), (3, [100,1300,900,1450])]
0     base            [(0, [50,50,950,250]),   (1, [50,300,950,450]),  (2, [150,550,850,800]), (3, [50,900,950,1050])]
1     lora            [(0, [50,100,950,250]),  (1, [50,300,500,450]),  (2, [550,300,950,550]), (3, [50,1250,950,1350])]
1     base            [(0, [50,80,950,280]),   (1, [50,320,950,480]),  (2, [50,520,950,850]),  (3, [50,1200,950,1350])]
2     lora            [(0, [50,50,950,250]),   (1, [50,300,950,450]),  (2, [50,550,950,750]),  (3, [50,900,950,1000])]
2     base            [(0, [400,80,600,280]),  (1, [350,320,650,520]), (2, [50,560,950,850]),  (3, [350,900,650,1050])]
```

Conclusion: outputs diverge - the LoRA is applying. Run 1 lora produced a two-column layout
(subheading and body side-by-side) which the base model never did. But the effect is subtle.

---

## Root Cause: MoE Expert Layer Inaccessibility

### Key distribution in lora2_layout adapter (480 total keys)

| Group | Keys | Mean norm | Applied by vLLM |
|---|---|---|---|
| Attention (q/k/v/o_proj) | 80 | 1.39 | Yes |
| Shared expert MLP | 240 | 1.30 | Yes |
| Experts base_layer | 80 | 22.40 | No |
| Experts direct lora | 80 | 20.81 | No |

The expert layer keys (`mlp.experts.base_layer.*` and `mlp.experts.lora_*`) have norms
10-17x higher than the attention/shared expert keys. These are where the model concentrated
most of its learning - and vLLM cannot apply them.

### Why this happens

When PEFT targets `gate_proj`/`up_proj`/`down_proj` on a MoE model, those names exist inside
each individual expert in the fused expert pool. PEFT cannot reach individual experts through
the fused kernel interface, so it wraps the `experts` module container as a whole, producing
`mlp.experts.base_layer.lora_A.weight` keys. vLLM's LoRA loader has no handler for this
pattern and silently skips them.

The 400 non-`base_layer` keys (attention + shared expert) are applied correctly, but they
represent a small fraction of the model's capacity for this task.

### Why outputs are identical at temperature=0.0

At greedy decoding, both models collapse to the same most-probable token sequence. The LoRA
shifts the probability distribution but not enough to change the argmax. This is expected
behavior when adapter magnitude is low relative to base model confidence - it does not mean
the adapter has zero effect.

---

## Fix: Retrain Attention-Only

Retrain `lora2_layout` targeting only `q_proj`, `k_proj`, `v_proj`, `o_proj`. This forces
all learned signal into keys vLLM can apply. The adapter will be smaller (80 keys vs 480)
but fully effective.

`train.py` updated - `target_modules` already changed to attention-only.

Output: `/workspace/outputs/lora2_layout_attn_only`

### Post-training steps for attention-only adapter

- Key remap: likely not needed (attention keys don't have the VL nesting issue) - verify
  after training by checking for `language_model` in key names
- adapter_config.json fix: still needed (Unsloth adds `target_parameters`/`auto_mapping`
  regardless of target_modules)

### Verify keys after training

```bash
docker run --rm --entrypoint python3 \
  -v /home/haidij/qwen-train/outputs/lora2_layout_attn_only/lora_adapter:/models/lora:ro \
  vllm-qwen3.5-gb10-patched \
  -c "
from safetensors import safe_open
f = safe_open('/models/lora/adapter_model.safetensors', framework='pt', device='cpu')
keys = sorted(f.keys())
print('Total keys:', len(keys))
print('First 3:', keys[:3])
old = [k for k in keys if 'language_model' in k]
base_layer = [k for k in keys if 'base_layer' in k]
print('Old prefix keys:', len(old), '(should be 0)')
print('base_layer keys:', len(base_layer), '(should be 0)')
"
```

---

## Out-of-Range Bbox Issue

The layout LoRA occasionally outputs `y` values > 1000 despite the prompt constraint.
Training data was clean (0 out-of-range bboxes in 15360 training examples).

Cause: MoE expert layers not adapted means the hard constraint is not reinforced as strongly.
The base model's expert layers can override the LoRA's learned behavior on attention layers.

Fix added in `generation/pipeline.py` after `predict_layout`: shift overflowing bboxes
back onto the canvas preserving bbox height/width.

```python
for e in elements:
    if "bbox" in e:
        x0, y0, x1, y1 = e["bbox"]
        if x1 > 1000:
            x0 = max(0, x0 - (x1 - 1000))
            x1 = 1000
        if y1 > 1000:
            y0 = max(0, y0 - (y1 - 1000))
            y1 = 1000
        e["bbox"] = [max(0, x0), max(0, y0), x1, y1]
```

---

## Compare Script

`tools/compare_lora.py` - runs N samples at a given temperature against both LoRA and base model.

```bash
# 3 samples at temperature 0.7 (default)
python3 tools/compare_lora.py

# 5 samples at temperature 0.4
python3 tools/compare_lora.py 5 0.4
```
