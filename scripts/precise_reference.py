"""Precise Reference — NovelAI-style reference images for Anima, in Forge Neo.

Runs SnapRef v3 (0ppxnhximxr/snapref-v3): Anima reads each reference itself, once, and the
image's self-attention then reads what it made of it at every step. lib_stagehand/snapref.py
holds the port, adapter_runtime.py the loaded adapter; NOTES.md has the blind test that picked
it over the IP-Adapter this used before. A Pose card runs a second adapter, Role Ref KV, for the
first part of the steps (POSE_STEPS).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

from modules import errors, script_callbacks, scripts, shared
from modules.paths_internal import data_path
from modules.prompt_parser import SdConditioning

from lib_stagehand import adapter_runtime, anima_hooks, pose_depth, snapref
from lib_stagehand.snapref import flatten, has_image, image_key

# NovelAI's three types, each a mode of the adapter (snapref.modes), and a pose picture.
REFERENCE_TYPES = ("Character", "Style", "Character & Style", "Pose")
POSE_STEPS = 0.5  # the share of the steps a pose picture is read for (blind-tested against 0.3: NOTES.md)
POSE_MEGAPIXELS = 0.5625  # what Role Ref KV was trained on
# For people who've never used NovelAI: collapsed under the panel's title until asked for.
HELP = """<details class="nai-help"><summary>How to use</summary><div>
<p>Copies something from a picture. Your prompt still sets the scene.</p>
<ol>
<li><b>A pose:</b> <b>+ Add pose</b>. It copies the pose and camera angle, not the person. Describe the pose in the
prompt too. <b>Match size</b> gives the image the picture's shape, so the pose isn't squashed.</li>
<li><b>Two characters in a pose:</b> drag each one's box onto her in the picture. <b>Depth ControlNet</b> helps them
hold it.</li>
<li><b>A character's look:</b> the <b>Reference</b> tab on her card. It goes only into her part of the image.</li>
<li><b>An art style</b>, or a character from the main prompt: <b>+ Add reference</b>. Two different characters here blend
into one.</li>
<li><b>Still describe the character</b>, above all the <b>eye color</b>.</li>
<li><b>Also use in:</b> a reference only guides the first pass, which looked best in testing. Tick ADetailer if a face
drifts away from it.</li>
</ol>
<p>Up to 4 pictures, about 1 megapixel each. Anima only.</p>
</div></details>"""

# Cards are pre-built and revealed by "+": Gradio can't add components at runtime.
MAX_REFS = 4
CARD_FIELDS = 4  # image, type, strength, fidelity
# per card, added after [cards..., ADetailer (the old panel-wide flag), on]: for, in Hires, in ADetailer
EXTRA_FIELDS = 3
# and after those, one per card: a Pose card's depth ControlNet with 2+ characters
TARGETS = ["Whole image"] + [f"Character {n}" for n in range(1, 11)]  # Character Prompts' 10 cards
# A deleted character's cards are hidden with "deleted Character 2" as their target, image and
# all, so an undo can show them again (_act); _cards never uses them.
DROPPED = "deleted "
INFOTEXT = ("image", "type", "strength", "fidelity", "for", "hires", "ADetailer", "depth")


def _target(value):
    """'Character 2' (or 2, from an API caller) -> 2; anything else is the whole image."""
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        return None
    match = re.fullmatch(r"(?:Character )?(\d+)", str(value).strip())
    return int(match[1]) if match else None


def _cards(args):
    """Per card: (image, type, strength, fidelity, target, in Hires, in ADetailer, depth). Forge's
    API pads an older caller's shorter list with the UI defaults (whole image, in neither
    pass); its panel-wide ADetailer flag, when set, still puts every card in ADetailer.
    A deleted character's card (DROPPED, kept for an undo) has no image: it's never used."""
    base = MAX_REFS * CARD_FIELDS
    legacy = len(args) > base and bool(args[base])
    extra = list(args[base + 2 :])
    depth = extra[MAX_REFS * EXTRA_FIELDS :] + [True] * MAX_REFS
    out = []
    for i in range(MAX_REFS):
        more = extra[i * EXTRA_FIELDS : (i + 1) * EXTRA_FIELDS]
        target, hires, adetailer = more if len(more) == EXTRA_FIELDS else (None, False, False)
        card = tuple(args[i * CARD_FIELDS : (i + 1) * CARD_FIELDS])
        if card and isinstance(target, str) and target.startswith(DROPPED):
            card = (None,) + card[1:]
        out.append(card + (_target(target), bool(hires), bool(adetailer) or legacy, bool(depth[i])))
    return out


# The browser never says where a dropped file came from (and Gradio hands over the pixels, not
# the file), so each reference is kept as a copy here, and that path goes into the image's PNG
# info: pasting the image -- or a batch tab re-running it -- loads the reference back.
REFERENCE_DIR = os.path.join(data_path, "outputs", "stagehand references")
_KEPT = re.compile(r"reference [0-9a-f]{12}\.png")  # _keep's names


def _kept(path):
    """The file, when path is one of the kept copies, else None. A PNG info (or an API caller)
    can name any file; only these get opened or handed to Gradio to serve."""
    if not isinstance(path, str) or not os.path.isfile(path):
        return None
    real = os.path.realpath(path)
    inside = os.path.normcase(os.path.dirname(real)) == os.path.normcase(os.path.realpath(REFERENCE_DIR))
    return real if inside and _KEPT.fullmatch(os.path.basename(real)) else None


def _as_array(image):
    """UI images arrive as PIL, API callers send base64 or a kept copy's path; "" is no image."""
    if not has_image(image):
        return None
    if isinstance(image, str):
        if os.path.isfile(image):
            if not _kept(image):
                print(f"[Precise Reference] {image} isn't one of the kept references in {REFERENCE_DIR} -- skipped")
                return None
            with Image.open(_kept(image)) as im:
                return flatten(im)
        from modules.api.api import decode_base64_to_image

        image = decode_base64_to_image(image)
    return flatten(image)


def _keep(array) -> str:
    """Path of the kept copy of a reference (as used: transparency already flattened). Named
    by content, so the same reference is kept once however often it's used."""
    path = os.path.join(REFERENCE_DIR, f"reference {image_key(array)[:12]}.png")
    if not os.path.exists(path):
        os.makedirs(REFERENCE_DIR, exist_ok=True)
        # a full disk mid-save must not leave a broken file that exists() then reuses forever
        tmp = path + ".tmp"
        Image.fromarray(array).save(tmp, format="PNG")
        os.replace(tmp, path)
    return path


def _pasted_image(params, n):
    """Paste: the kept copy back into card n -- or an empty card, when the image had none."""
    if "Steps" not in params:
        return None
    path = params.get(f"PR {n} image")
    if _kept(path):
        return gr.update(value=_kept(path))
    if path:
        print(f"[Precise Reference] reference {n} at {path} is gone, or isn't one of the kept copies -- card left empty")
    return gr.update(value=None)


def _enabled() -> bool:
    """Settings > Stagehand > Precise Reference. Off, show() keeps Forge from building the
    section or ever running the script, so its XYZ axes and ADetailer hook (set up in ui())
    never appear either."""
    return bool(getattr(shared.opts, "stagehand_precise_reference", True))


def _fill_defaults(params):
    """What a card the PNG info doesn't spell out had. Images from before the per-card
    options: every reference was in the hires pass, and in ADetailer's when "PR in
    ADetailer" was set."""
    legacy = str(params.get("PR in ADetailer", "False"))
    for n in range(1, MAX_REFS + 1):
        old = f"PR {n} image" in params and f"PR {n} hires" not in params
        params.setdefault(f"PR {n} type", "Character")
        params.setdefault(f"PR {n} strength", 1.0)
        params.setdefault(f"PR {n} fidelity", 1.0 if f"PR {n} image" in params else EMPTY[3])  # a fresh card: today's default
        params.setdefault(f"PR {n} for", TARGETS[0])
        params.setdefault(f"PR {n} hires", "True" if old else "False")
        params.setdefault(f"PR {n} ADetailer", legacy if old else "False")
        params.setdefault(f"PR {n} depth", "False" if params[f"PR {n} type"] == "Pose" else "True")  # a pose from before it existed
    return params


def _defaults_on_paste(infotext, params):
    """Pasting restores the references exactly, including having none."""
    if "Steps" not in params or not _enabled():
        return
    _fill_defaults(params)


script_callbacks.on_infotext_pasted(_defaults_on_paste)


_xyz_registered = False


def _register_xyz() -> None:
    global _xyz_registered
    if _xyz_registered:
        return

    module = None
    for data in scripts.scripts_data:
        if data.script_class.__module__ in ("xyz_grid.py", "scripts.xyz_grid"):
            module = data.module
            break
    if module is None:
        return

    def apply(field):
        def setter(p, x, xs):
            overrides = getattr(p, "_pr_xyz", None)
            if overrides is None:
                overrides = {}
                setattr(p, "_pr_xyz", overrides)
            overrides[field] = float(x)

        return setter

    # Keyed by card position, since a card's type is chosen in the UI.
    for i in range(MAX_REFS):
        module.axis_options.extend(
            [
                module.AxisOption(f"[Precise Ref] Ref {i + 1} strength", float, apply(f"{i}:strength")),
                module.AxisOption(f"[Precise Ref] Ref {i + 1} fidelity", float, apply(f"{i}:fidelity")),
            ]
        )

    _xyz_registered = True


def _hook_adetailer() -> None:
    """ADetailer's face pass runs only the scripts named in its "Script names" setting. When
    a generation has a card ticked for ADetailer, this script joins that pass's filtered list
    for that generation only -- the setting itself is never touched."""
    for data in scripts.scripts_data:
        cls = data.script_class
        if Path(data.path).stem != "!adetailer" or not hasattr(cls, "script_filter"):
            continue
        if getattr(cls.script_filter, "_pr_hooked", False):
            return
        original = cls.script_filter

        def script_filter(self, p, *args, **kwargs):
            runner, script_args = original(self, p, *args, **kwargs)
            if getattr(p, "_pr_in_adetailer", False):
                ours = [s for s in p.scripts.alwayson_scripts if Path(s.filename).stem == "precise_reference"]
                runner.alwayson_scripts = runner.alwayson_scripts + [s for s in ours if s not in runner.alwayson_scripts]
                runner._pr_xyz = getattr(p, "_pr_xyz", None)  # an XYZ cell's strength, not the UI's
            return runner, script_args

        script_filter._pr_hooked = True
        cls.script_filter = script_filter
        return


def _adder(kind):
    """The panel's + buttons: a fresh whole-image card (what a hidden card kept -- a deleted
    character's image, a target an undo left -- is reset)."""

    def add(shown):
        shown = list(shown)
        fields = [gr.update()] * (MAX_REFS * len(EMPTY))
        if False in shown:
            i = shown.index(False)
            shown[i] = True
            fields[i * len(EMPTY) : (i + 1) * len(EMPTY)] = (EMPTY[0], kind) + EMPTY[2:]
        else:
            gr.Warning(f"All {MAX_REFS} references are in use. Remove one first.")
        return [shown] + [gr.update(visible=v) for v in shown] + fields

    return add


EMPTY = (None, "Character", 1.0, 1.0, TARGETS[0], False, False, True)  # a fresh card's fields


def _act(text, shown, *values):
    """What a character card does to her references (stagehand.js writes it, as JSON):
    add n -- a new card for character n; drop n -- hide hers, kept for an undo (her card was
    deleted); copy from to -- her references again for the duplicate, as many as fit; swap a b
    -- the cards were reordered; targets [...] -- an undo / redo puts them back (and shows a
    deleted character's again, or hides them).
    values: every card's (image, type, strength, fidelity, for, hires, ADetailer, depth)."""
    shown = list(shown)
    size = len(EMPTY)
    cards = [list(values[i * size : (i + 1) * size]) for i in range(MAX_REFS)]
    try:
        action = json.loads(text)
        op = action["op"]
    except (ValueError, KeyError, TypeError):
        op = None
    target = lambda n: f"Character {int(n)}"  # noqa: E731
    owner = lambda card: _target(card[4])  # noqa: E731
    free = [i for i in range(MAX_REFS) if not shown[i]]
    if op == "add" and free:
        i = free[0]
        shown[i], cards[i] = True, list(EMPTY[:4]) + [target(action["n"])] + list(EMPTY[5:])
    elif op == "add":
        gr.Warning(f"All {MAX_REFS} references are in use. Remove one first.")
    elif op == "drop":
        for i in range(MAX_REFS):
            if shown[i] and owner(cards[i]) == int(action["n"]):
                shown[i], cards[i][4] = False, DROPPED + target(action["n"])
    elif op == "copy":
        hers = [i for i in range(MAX_REFS) if shown[i] and owner(cards[i]) == int(action["from"])]
        for i, j in zip(hers, free):
            shown[j], cards[j] = True, cards[i][:4] + [target(action["to"])] + cards[i][5:]
        if len(hers) > len(free):
            gr.Warning(f"Copied {len(free)} of her {len(hers)} references: {MAX_REFS} at most.")
    elif op == "swap":
        a, b = int(action["a"]), int(action["b"])
        for card in cards:
            card[4] = target(b) if owner(card) == a else target(a) if owner(card) == b else card[4]
    elif op == "targets":
        for i, value in enumerate(list(action["values"])[:MAX_REFS]):
            if not isinstance(value, str):
                continue
            if shown[i] and value == DROPPED + str(cards[i][4]):  # a redo of her delete
                shown[i], cards[i][4] = False, value
            elif shown[i] and not value.startswith(DROPPED):
                cards[i][4] = value
            elif not shown[i] and cards[i][4] == DROPPED + value:  # an undo of it: her card as it was
                shown[i], cards[i][4] = True, value
    # a hidden card's image is left as it is: sent back, it could reveal the card (_revealer)
    return [shown] + [gr.update(visible=v) for v in shown] + [
        v if j or shown[i] else gr.update() for i, card in enumerate(cards) for j, v in enumerate(card)]


def _remover(i):
    def remove(shown):
        shown = list(shown)
        shown[i] = False
        # back to a fresh card, so the next "+" doesn't reopen the old settings
        return (shown, gr.update(visible=False)) + EMPTY

    return remove


def _revealer(i):
    """A pasted reference lands in a hidden card; show the card when that happens."""

    def reveal(image, shown):
        if not has_image(image) or shown[i]:
            return gr.update(), gr.update()
        shown = list(shown)
        shown[i] = True
        return shown, gr.update(visible=True)

    return reveal


def _release(p):
    """Everything this puts on the model comes off: the references' patches, then the depth ControlNet.
    Both sit on the same layers, and Forge puts back whatever it found there when it patched: patches
    left on until the next image kept a ControlNet that was long gone, and every image after that failed
    (or the ControlNet silently did nothing). Nothing else in Forge uses object patches."""
    objects = getattr(p.sd_model, "forge_objects", None)
    if objects is not None:
        objects.unet.unpatch_model(unpatch_weights=False)
    pose_depth.clear()
    for session in getattr(p, "_pr_sessions", []):  # reference K/V, ~0.9 GB each on the GPU
        session.clear()
    p._pr_sessions = []


class PreciseReference(scripts.Script):
    # javascript/stagehand.js moves the panel under the prompt boxes; a script
    # group would be left behind in the scripts column as an empty frame.
    create_group = False
    cards = MAX_REFS  # forge link reads the arg layout from this

    def title(self):
        return "Precise Reference"

    def show(self, is_img2img):
        return scripts.AlwaysVisible if _enabled() else False

    def ui(self, is_img2img):
        for setup in (_register_xyz, _hook_adetailer):
            try:
                setup()
            except Exception as e:  # without the panel, every generation would fail on its args
                print(f"[Precise Reference] {setup.__name__} failed, carrying on without it: {e!r}")
        tab = "i2i" if is_img2img else "t2i"
        components = []
        infotext = []

        with gr.Column(elem_id=f"nai_{tab}_pr", elem_classes=["nai-panel"]):
            # The feature's on/off: shown as a pill in the Stagehand header (javascript/stagehand.js).
            on = gr.Checkbox(value=True, label="Precise Reference", elem_id=f"nai_{tab}_pr_on", elem_classes=["nai-hidden"])
            with gr.Row(elem_classes=["nai-head"]):
                gr.HTML('<div class="nai-section">References</div>', elem_classes=["nai-title-cell"])
                # the old panel-wide "also in ADetailer": kept as an arg for API callers, now per card
                in_adetailer = gr.Checkbox(value=False, visible=False)
                gr.HTML('<span class="nai-hint">for the whole image</span>', elem_classes=["nai-title-cell"])
                gr.HTML("", elem_classes=["nai-spacer"])  # pushes the add button to the right
                add_pose = gr.Button("+ Add pose", elem_classes=["nai-add", "nai-add-pose"], min_width=40, scale=0)
                add = gr.Button("+ Add reference", elem_classes=["nai-add", "nai-add-ref"], min_width=40, scale=0)
            shown = gr.State([False] * MAX_REFS)
            # a character card's add / delete / duplicate / reorder, from stagehand.js (_act)
            action = gr.Textbox(value="", elem_id=f"nai_{tab}_pr_action", elem_classes=["nai-hidden"], show_label=False, container=False)
            cards = []
            buttons = [add, add_pose]
            extras = []
            depths = []
            every = []  # each card's fields in _act's order

            for i in range(MAX_REFS):
                # stagehand.js moves a character's card into her Character Prompts card's Reference tab
                with gr.Group(visible=False, elem_id=f"nai_{tab}_pr{i + 1}", elem_classes=["nai-card", "nai-ref-card"]) as card:
                    with gr.Row(equal_height=False):
                        image = gr.Image(
                            show_label=False,
                            # Not "filepath": Forge's patched save_pil_to_file rejects the
                            # `name` Gradio passes it, and every upload failed.
                            type="pil",
                            image_mode="RGBA",  # keep alpha so it can be flattened onto white
                            height=170,
                            sources=["upload", "clipboard"],
                            elem_id=f"nai_{tab}_pr{i + 1}_image",
                            elem_classes=["nai-ref-image"],
                            scale=1,
                            min_width=140,
                        )
                        with gr.Column(scale=3, min_width=220):
                            with gr.Row(elem_classes=["nai-card-head", "nai-ref-head"]):
                                kind = gr.Dropdown(list(REFERENCE_TYPES), value="Character", show_label=False, container=False,
                                                   elem_id=f"nai_{tab}_pr{i + 1}_type", elem_classes=["nai-ref-type"], scale=0, min_width=180)
                                # stagehand.js puts "Match size" here, and shows depth on a whole-image pose with 2+ characters
                                depth = gr.Checkbox(value=True, label="Depth ControlNet", elem_id=f"nai_{tab}_pr{i + 1}_depth", elem_classes=["nai-auto", "nai-ref-depth"], scale=0, min_width=0)
                                # "Whole image" or "Character N": stagehand.js shows it in her card's Reference tab
                                target = gr.Textbox(value=TARGETS[0], show_label=False, container=False,
                                                    elem_id=f"nai_{tab}_pr{i + 1}_for", elem_classes=["nai-hidden", "nai-ref-for"])
                                gr.HTML("", elem_classes=["nai-spacer"])
                                remove = gr.Button("🗑", elem_classes=["nai-icon", "nai-remove-ref"], min_width=36, scale=0)
                            strength = gr.Slider(label="Strength", elem_classes=["nai-ref-strength"], minimum=0.0, maximum=2.0, step=0.01, value=1.0)
                            fidelity = gr.Slider(label="Fidelity", elem_classes=["nai-ref-fidelity"], minimum=0.0, maximum=1.0, step=0.01, value=1.0)
                            # off: only the first pass uses it (best in the blind test); one line, see style.css
                            with gr.Row(elem_classes=["nai-ref-passes"]) as passes:
                                gr.HTML('<span class="nai-hint">Also use in:</span>', elem_classes=["nai-ref-passes-label"])
                                hires = gr.Checkbox(value=False, label="Hires fix", elem_id=f"nai_{tab}_pr{i + 1}_hires", elem_classes=["nai-auto", "nai-ref-hires"], scale=0, min_width=0)
                                adetailer = gr.Checkbox(value=False, label="ADetailer (faces)", elem_id=f"nai_{tab}_pr{i + 1}_adetailer", elem_classes=["nai-auto", "nai-ref-adetailer"], scale=0, min_width=0)
                cards.append(card)
                buttons.append(remove)

                remove.click(fn=_remover(i), inputs=[shown], outputs=[shown, card, image, kind, strength, fidelity, target, hires, adetailer, depth], show_progress=False)
                # a pose picture has neither
                kind.change(fn=lambda k: [gr.update(visible=k != "Pose")] * 2, inputs=[kind], outputs=[fidelity, passes], show_progress=False)
                image.change(fn=_revealer(i), inputs=[image, shown], outputs=[shown, card], show_progress=False)

                fields = [image, kind, strength, fidelity]
                components += fields
                extras += [target, hires, adetailer]
                depths.append(depth)
                every += [image, kind, strength, fidelity, target, hires, adetailer, depth]
                infotext += [
                    (image, lambda params, n=i + 1: _pasted_image(params, n)),
                    (kind, f"PR {i + 1} type"),
                    (strength, f"PR {i + 1} strength"),
                    (fidelity, f"PR {i + 1} fidelity"),
                    (target, f"PR {i + 1} for"),
                    (hires, f"PR {i + 1} hires"),
                    (adetailer, f"PR {i + 1} ADetailer"),
                    (depth, f"PR {i + 1} depth"),
                ]

            for button, kind in ((add, "Character"), (add_pose, "Pose")):
                button.click(fn=_adder(kind), inputs=[shown], outputs=[shown] + cards + every, show_progress=False)
            action.input(fn=_act, inputs=[action, shown] + every, outputs=[shown] + cards + every, show_progress=False)
            gr.HTML(HELP)
            components.append(in_adetailer)
            for component in components + extras + depths + buttons + [action]:
                # ui-config.json keys come from a component's LABEL, so every card would
                # collapse onto one entry -- and a saved entry overrides the code.
                component.do_not_save_to_config = True

        # pasting an image made with references switches the feature on
        infotext.append((on, lambda params: True if any(params.get(f"PR {n} image") for n in range(1, MAX_REFS + 1)) else None))
        self.infotext_fields = infotext
        self.paste_field_names = [label for _, label in infotext if isinstance(label, str)]
        # [4 x (image, type, strength, fidelity), ADetailer (old, panel-wide), on/off,
        #  4 x (for, in Hires, in ADetailer), 4 x depth]: added fields go last
        return components + [on] + extras + depths

    def args_from_infotext(self, params):
        """This script's args for re-running an image from its PNG info (the batch hires-fix
        tab calls this): its references come back from the kept copies. None if it had none."""
        params = _fill_defaults(dict(params))
        args, extras, depths, found = [], [], [], False
        for n in range(1, MAX_REFS + 1):
            path = params.get(f"PR {n} image")
            path = _kept(path)
            found = found or path is not None
            try:
                strength, fidelity = float(params[f"PR {n} strength"]), float(params[f"PR {n} fidelity"])
            except (TypeError, ValueError):
                strength, fidelity = 1.0, 1.0
            args += [path, params[f"PR {n} type"], strength, fidelity]
            extras += [params[f"PR {n} for"], str(params[f"PR {n} hires"]) == "True", str(params[f"PR {n} ADetailer"]) == "True"]
            depths.append(str(params[f"PR {n} depth"]) == "True")
        return args + [False, True] + extras + depths if found else None

    def process(self, p, *args):
        _release(p)  # what an interrupted or failed generation left

    def before_hr(self, p, *args):
        _release(p)  # the first pass's

    def process_before_every_sampling(self, p, *args, **kwargs):
        p._pr_sessions = []
        on = args[MAX_REFS * CARD_FIELDS + 1] if len(args) > MAX_REFS * CARD_FIELDS + 1 else True
        cards = _cards(args)
        if on is False or not any(has_image(card[0]) for card in cards):
            return
        overrides = getattr(p, "_pr_xyz", None) or getattr(getattr(p, "scripts", None), "_pr_xyz", None) or {}
        # A copied p (XYZ cells) shares extra_generation_params: start from a clean slate.
        p.extra_generation_params.pop("PR in ADetailer", None)
        if not getattr(p, "is_hr_pass", False):  # a hires fix keeps its first pass's: that's where a pose was used
            p.extra_generation_params.pop("PR engine", None)
        for i in range(MAX_REFS):
            for key in INFOTEXT:
                p.extra_generation_params.pop(f"PR {i + 1} {key}", None)

        unet = p.sd_model.forge_objects.unet
        blocks = anima_hooks.hook_blocks(getattr(unet.model, "diffusion_model", None))
        if not blocks:
            print("[Precise Reference] the adapter is trained for Anima only; this checkpoint isn't Anima -- skipping.")
            return
        try:
            adapter = adapter_runtime.adapter()
        except FileNotFoundError as e:  # one line and a note in the image info, not a traceback per image
            print(f"[Precise Reference] {e}")
            p.comment(f"Precise Reference skipped: {e}")
            return
        if len(blocks) != adapter.blocks:  # e.g. the 40-block anima29B
            print(f"[Precise Reference] the adapter has weights for {adapter.blocks} blocks; this checkpoint has {len(blocks)} -- skipping.")
            return

        role = None
        if any(card[1] == "Pose" and has_image(card[0]) for card in cards):
            reason = None
            if getattr(p, "inpaint_full_res", False) and getattr(p, "image_mask", None) is not None:
                reason = "a pose picture is for the whole image, and this inpaints only the masked part"
            else:
                try:
                    role = adapter_runtime.pose_adapter()
                except FileNotFoundError as e:
                    reason = str(e)
            if reason and not getattr(p, "_ad_inner", False):  # (ADetailer's passes sit it out anyway)
                print(f"[Precise Reference] Pose skipped: {reason}")
                p.comment(f"Precise Reference: Pose skipped: {reason}")
            if role is None:
                cards = [(None, *card[1:]) if card[1] == "Pose" else card for card in cards]

        # Which pass this is: the first, the hires fix's (Batch Hires-Fix runs only that one),
        # or one of ADetailer's faces -- which hands over every script when its "only selected
        # scripts" is off, so a card not ticked for it must be kept out here.
        hr = bool(getattr(p, "is_hr_pass", False))
        inner = bool(getattr(p, "_ad_inner", False))
        face = getattr(p, "_nai_character", None)  # whose face, from Character Prompts' matching
        numbers = (getattr(p, "_nai_chars", None) or {}).get("numbers") or []

        # Encode every card before recording any: one that fails must not leave the
        # infotext claiming references that were never applied. Every card in use is
        # recorded, also on a pass it sits out, so the image keeps all of them.
        used, applied = [], []
        posed, pose_map = False, None  # a whole-image pose is in use; the picture for the depth ControlNet
        for i, (source, kind, strength, fidelity, target, in_hires, in_adetailer, depth) in enumerate(cards):
            image = _as_array(source)
            strength = float(overrides.get(f"{i}:strength", strength))
            fidelity = min(max(float(overrides.get(f"{i}:fidelity", fidelity)), 0.0), 1.0)
            if kind == "Pose":  # it fits the whole picture, not a face crop; and the first pass settles the pose
                fidelity, in_hires, in_adetailer = 1.0, False, False
            if image is None or strength <= 0.0:  # (older images could have a negative one, which SnapRef can't do)
                continue
            try:
                path = _keep(image)
            except OSError as e:  # the reference still applies; only its PNG info path is lost
                print(f"[Precise Reference] couldn't keep a copy of reference {i + 1}: {e!r}")
                path = None
            used.append((i, kind, strength, fidelity, path, target, in_hires, in_adetailer))
            if (hr and not in_hires) or (inner and not in_adetailer):
                continue
            if inner and target is not None and target != face:
                continue  # another character's face, or one no character owns
            if not inner and target is not None and target not in numbers:
                if not hr:
                    note = f"reference {i + 1} is for Character {target}, who isn't in this image -- skipped"
                    print(f"[Precise Reference] {note}")
                    p.comment(f"Precise Reference: {note}")
                continue
            if kind == "Pose" and target is None:
                if posed:  # they'd land on the same spot
                    p.comment(f"Precise Reference: pose {i + 1} skipped: only one for the whole image")
                    continue
                posed, pose_map = True, image if depth else None
            # Fidelity: at 1 only the positive pass reads the reference, at 0 both passes do, so
            # CFG stops amplifying it. A face crop is all one character's: there it goes everywhere.
            applied.append((image, kind, strength, fidelity, None if inner else target))
        if not used:
            return

        if not inner:
            # ADetailer's face pass runs only its selected scripts: _hook_adetailer adds this one.
            # (A card in it: better likeness in testing, and ~3 s/image faster since the model
            # isn't re-patched between passes.)
            p._pr_in_adetailer = any(card[-1] for card in used)
        for i, kind, strength, fidelity, path, target, in_hires, in_adetailer in used:
            if path:
                p.extra_generation_params[f"PR {i + 1} image"] = path
            p.extra_generation_params[f"PR {i + 1} type"] = kind
            p.extra_generation_params[f"PR {i + 1} strength"] = round(strength, 3)
            p.extra_generation_params[f"PR {i + 1} fidelity"] = round(fidelity, 3)
            if target is not None:
                p.extra_generation_params[f"PR {i + 1} for"] = f"Character {target}"
            p.extra_generation_params[f"PR {i + 1} hires"] = in_hires
            p.extra_generation_params[f"PR {i + 1} ADetailer"] = in_adetailer
            if kind == "Pose":
                p.extra_generation_params[f"PR {i + 1} depth"] = cards[i][-1]
        if not applied:
            return

        where = "ADetailer" if inner else "hires" if hr else "first pass"
        poses = [card for card in applied if card[1] == "Pose"]
        looks = [card for card in applied if card[1] != "Pose"]
        # pasted images from before "PR engine" were the IP-Adapter's
        p.extra_generation_params.setdefault("PR engine", " + ".join(["SnapRef v3"] * bool(looks) + ["Role Ref KV v3.1"] * bool(poses)))
        # Two or more characters hold a pose better with a depth ControlNet on top; one doesn't need it.
        if pose_map is not None and len(numbers) > 1:
            try:
                reason = "ControlNet is already on" if pose_depth.users_own(p) else pose_depth.missing()
                if not reason:
                    pose_depth.apply(p, pose_map, **kwargs)
                    p.extra_generation_params["PR engine"] += " + depth"
            except Exception as e:  # the pose itself still applies
                errors.report("[Precise Reference] depth ControlNet failed", exc_info=True)
                reason = repr(e)
            if reason:
                print(f"[Precise Reference] depth skipped: {reason}")
                p.comment(f"Precise Reference: depth skipped: {reason}")
            unet = p.sd_model.forge_objects.unet
        vae = p.sd_model.forge_objects.vae

        def references(cards, modes, *megapixels):
            return [snapref.Reference(adapter_runtime.reference_latent(image, vae, *megapixels), mode, strength, fidelity, target)
                    for (image, _, strength, fidelity, target), mode in zip(cards, modes)]

        session = None
        if looks:
            context = p.sd_model.get_learned_conditioning(SdConditioning([""], is_negative_prompt=True))[0]
            modes = snapref.modes([(kind, target) for _, kind, _, _, target in looks])
            session = snapref.Session(adapter, references(looks, modes), context, anima_hooks.REGIONS_KEY)
            unet = session.patch(unet)
            p._pr_sessions.append(session)
        if poses:
            # The pose, with the characters' own references, decides the first part of the steps; then
            # the looks take over, better at faces and style.
            cast = [card for card in looks if card[1] != "Style"] + poses
            pose = snapref.RoleSession(role, references(cast, ["pose" if card[1] == "Pose" else "character" for card in cast], POSE_MEGAPIXELS),
                                       role.context, anima_hooks.REGIONS_KEY)
            state = shared.state
            steps = float(getattr(shared.opts, "stagehand_pose_steps", POSE_STEPS))
            if steps != POSE_STEPS:
                p.extra_generation_params["PR pose steps"] = steps
            unet = snapref.pose_first(pose.patch(unet), pose, session, lambda: state.sampling_step < steps * state.sampling_steps)
            p._pr_sessions.append(pose)
        p.sd_model.forge_objects.unet = unet
        print(f"[Precise Reference] {where}: " + ", ".join(
            f"{kind} {strength:.2f} fid {fidelity:.2f}" + (f" -> Character {target}" if target is not None else "")
            for _, kind, strength, fidelity, target in applied))

    def postprocess_batch(self, p, *args, **kwargs):
        # each batch's sampling is over (ADetailer, which runs after this, makes its own)
        _release(p)

    def postprocess(self, p, processed, *args):
        _release(p)
