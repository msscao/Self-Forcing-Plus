"""
Utilities for merging a *frozen* pre-trained LoRA adapter (in the plain
`{module}.lora_A.weight` / `{module}.lora_B.weight` safetensors format used by
e.g. LightX2V's exported LoRA files) directly into a model's base weights.

This is distinct from `model.base.BaseModel._apply_lora`, which uses
`peft.inject_adapter_in_model` to add *trainable* LoRA adapters on top of a
model. The merge utility here is for permanently baking an already-trained,
domain-specific LoRA (e.g. a vertical-domain SFT adapter) into the base
weights before any further training starts -- the merged delta becomes part
of the frozen (or to-be-further-adapted) base weights and is not tracked as
a separate trainable adapter.
"""
import torch
from safetensors.torch import load_file


def merge_lora_into_model(model: torch.nn.Module, lora_path: str, strength: float = 1.0) -> int:
    """
    Merge a standard LoRA safetensors file (keys like
    `blocks.{i}.{self_attn|cross_attn}.{q,k,v,o}.lora_A[.default].weight` and
    the matching `lora_B` counterpart) directly into the corresponding
    `nn.Linear` base weights, in place.

    W' = W + strength * B @ A

    (Since these LoRA files have no explicit `.alpha` tensors, we use the
    common default convention alpha == rank, i.e. the (alpha/rank) scaling
    factor cancels out to 1.0, leaving only `strength` as the effective
    scale.)

    Args:
        model: the module to merge into (e.g. `WanModel`/`CausalWanModel`
            instance, i.e. `WanDiffusionWrapper.model`).
        lora_path: path to the LoRA safetensors file.
        strength: scaling factor applied to the merged delta (e.g. 0.5 to
            merge at half strength).

    Returns:
        Number of lora_A/lora_B pairs successfully merged.
    """
    state_dict = load_file(lora_path)

    lora_a_keys = [k for k in state_dict.keys() if ".lora_A" in k]
    applied = 0
    skipped = []
    for a_key in lora_a_keys:
        # a_key looks like: blocks.0.self_attn.q.lora_A.weight
        #                or: blocks.0.self_attn.q.lora_A.default.weight
        b_key = a_key.replace(".lora_A", ".lora_B")
        if b_key not in state_dict:
            skipped.append(a_key)
            continue

        # base_key: blocks.0.self_attn.q
        base_key = a_key.split(".lora_A")[0]
        module_path = base_key + ".weight"

        try:
            module = model
            *parents, attr = module_path.split(".")
            for p in parents:
                module = getattr(module, p) if not p.isdigit() else module[int(p)]
            base_weight = getattr(module, attr)
        except (AttributeError, IndexError, TypeError) as e:
            skipped.append(a_key + f" (resolve failed: {e})")
            continue

        lora_a = state_dict[a_key].to(base_weight.device, base_weight.dtype)
        lora_b = state_dict[b_key].to(base_weight.device, base_weight.dtype)
        delta = (lora_b @ lora_a) * strength
        with torch.no_grad():
            base_weight.data.add_(delta)
        applied += 1

    print(f"[LoRA merge] applied {applied}/{len(lora_a_keys)} pairs from {lora_path} "
          f"(strength={strength})")
    if skipped:
        print(f"[LoRA merge] skipped {len(skipped)} keys (first few): {skipped[:5]}")
    return applied
