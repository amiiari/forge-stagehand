"""Depth ControlNet from a pose picture, on top of the Pose card.

Two characters hold a pose better with both (NOTES.md). It runs Forge's own ControlNet script, on an
instance of its own: the ControlNet section's units, and their lines in the PNG info, stay the user's.
"""

from __future__ import annotations

import torch

from lib_stagehand.snapref import image_key

PREPROCESSOR, MODEL = "depth_anything_v2", "anima-lllite-depth-1"
WEIGHT, END = 0.7, 0.5  # blind-tested; END is where the Pose card stops too

_on = None  # (script, p, unit) on the model now


def _script(p):
    runner = getattr(p, "scripts", None)
    return next((s for s in getattr(runner, "alwayson_scripts", None) or [] if s.title() == "ControlNet"), None)


def users_own(p) -> bool:
    """A ControlNet unit is already switched on: that's the user's setup, and theirs wins."""
    script = _script(p)
    units = p.script_args[script.args_from : script.args_to] if script else []
    return any(u.get("enabled", True) if isinstance(u, dict) else getattr(u, "enabled", False) for u in units)


def missing() -> str | None:
    """What isn't installed, or None."""
    try:
        from lib_controlnet import global_state
    except ImportError:
        return "Forge's ControlNet is switched off"
    if MODEL not in global_state.get_all_controlnet_names():
        return f"{MODEL}.safetensors isn't in models\\ControlNet"
    if PREPROCESSOR not in global_state.get_all_preprocessor_names():
        return f"there is no {PREPROCESSOR} preprocessor"
    return None


def apply(p, image, **kwargs) -> None:
    """Before sampling: depth of `image` (RGB array), stretched over the whole picture like the pose is."""
    global _on
    from lib_controlnet.external_code import ControlNetUnit

    unit = ControlNetUnit(enabled=True, module=PREPROCESSOR, model=MODEL, weight=WEIGHT, guidance_end=END, image=image,
                          resize_mode="Just Resize", processor_res=1024, control_mode="Balanced", save_detected_map=False)
    key = (image_key(image), p.width, p.height, p.sd_model)  # (a hires checkpoint reloads the model between images)
    made, script = getattr(p, "_pr_depth", None) or (None, None)
    if made != key:  # a batch's later images use the same map
        script = type(_script(p))()
        try:
            # Forge keeps the depth model for everyone. Sampling is in inference mode, and loaded in that
            # it broke the user's own ControlNet depth ("Inference tensors do not track version counter")
            # and then this one, until a restart: load it as the ControlNet section does.
            with torch.inference_mode(False):
                script.process(p, unit)
        finally:  # process() writes a PNG info line; users_own() made sure the user has none
            for line in [k for k in p.extra_generation_params if k.startswith("ControlNet ")]:
                del p.extra_generation_params[line]
        p._pr_depth = (key, script)
    _on = (script, p, unit)
    script.process_before_every_sampling(p, unit, **kwargs)


def clear() -> None:
    """Off the model again, also after a generation that died halfway. The reference patches go first
    (precise_reference._release): they sit on the same layers, over this."""
    global _on
    if _on:
        script, p, unit = _on
        _on = None
        script.postprocess_batch_list(p, None, unit)
