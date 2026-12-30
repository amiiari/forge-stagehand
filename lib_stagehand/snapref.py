"""SnapRef v3 (0ppxnhximxr/snapref-v3), the reference adapter for Anima, for Precise Reference.

Adapted from github.com/ArcAnima/SnapRef-Forge-Neo (Apache-2.0, ArcAnima / SnapRef contributors):
the adapter format, the reference pass and the attention merge. Anima itself reads each reference
once, at timestep 0, with the adapter's "ref" LoRA on; every self-attention's keys and values of
that pass are kept, and the image's own self-attention (with the "tgt" LoRA on) reads them beside
its own keys at every step.

Changed from the extension: every reference is its own attention group with its own bias, so each
has its own Fidelity and, for a character's reference, her region: log(her weight) per image token.
Its merge is a softmax over all keys, so a token outside her region reads nothing of her reference.

A pose picture is read by a second adapter, Role Ref KV (RoleAdapter, RoleSession), for the first part
of the steps; pose_first() then hands over to SnapRef. Both run on the same Session.

Kept free of Forge imports so test_core.py can exercise it.
"""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from lib_stagehand.characters import at

try:
    import flash_attn_2_cuda  # Forge's --flash package
except Exception:
    flash_attn_2_cuda = None

KEY = "stagehand_snapref"
PREFIX = "anima_ref_kv."
MEGAPIXELS = 1.0  # what it was trained on
STYLE_FROM = 10 / 28  # next to a character's reference, a style one is read from this depth on


class Adapter:
    """lora: {module: {"ref"/"tgt": (down, up, scale)}}, on in every mode. branches: the LoRAs
    of one mode ("style", "duo"): {name: (stream, modes, {module: (down, up, scale)})}."""

    def __init__(self, path):
        from safetensors import safe_open

        with safe_open(str(path), framework="pt") as f:
            meta = json.loads((f.metadata() or {}).get("snapref") or (f.metadata() or {}).get("anima_ref_kv") or "{}")
            t = {k: f.get_tensor(k) for k in f.keys()}
        if meta.get("format") != "anima_ref_kv/1":
            raise ValueError(f"{path} isn't a SnapRef adapter")

        def pair(root, down, up):
            return self._weight(t, root + down), self._weight(t, root + up), float(t[root + "alpha"]) / t[root + down].shape[0]

        self.mode_embed = t[PREFIX + "mode_embed"]
        self.modes = meta["modes"]
        self.ref_t = int(meta.get("ref_t", 10))
        self.lora, modules = {}, {}
        for key in t:
            if key.startswith(PREFIX + "branch.") and key.endswith(".down"):
                branch, name = key[len(PREFIX + "branch.") : -len(".down")].split(".", 1)
                modules.setdefault(branch, {})[name] = pair(key[: -len("down")], "down", "up")
            elif key.startswith(PREFIX) and key.endswith(".lora_down"):
                stream, name = key[len(PREFIX) : -len(".lora_down")].split(".", 1)
                self.lora.setdefault(name, {})[stream] = pair(key[: -len("lora_down")], "lora_down", "lora_up")
        self.branches = {name: (spec["stream"], spec["modes"], modules[name]) for name, spec in (meta.get("branches") or {}).items()}
        names = set(self.lora).union(*(b[2] for b in self.branches.values()))
        self.blocks = 1 + max(int(n.split(".")[1]) for n in names if n.startswith("blocks."))

    @staticmethod
    def _weight(tensors, key):
        weight = tensors[key]
        if key + "_scale" in tensors:  # the FP8 file: a scale per row
            weight = weight.float() * tensors[key + "_scale"]
        return weight.to(torch.bfloat16)

    def branches_for(self, mode):
        return tuple(name for name, (_, modes, _) in self.branches.items() if mode in modes)


class RoleAdapter(Adapter):
    """Anima Role Ref KV v3.1 (AnticPan/Anima-Role-Ref-KV): characters and a pose picture. One LoRA, on
    in every pass; its reference pass reads the empty prompt it was trained with, stored in the file."""

    def __init__(self, path):
        from safetensors.torch import load_file

        t = load_file(str(path))
        self.context, self.branches, self.mode_embed, self.lora = t.pop("anima_role_ref_kv.empty_context"), {}, None, {}
        for key in [k for k in t if k.endswith(".lora_down.weight")]:
            root = key[: -len("lora_down.weight")]
            weights = t[key], t[root + "lora_up.weight"], float(t[root + "alpha"]) / t[key].shape[0]
            self.lora[root[len("diffusion_model."):-1]] = {"ref": weights, "tgt": weights}
        self.blocks = 1 + max(int(name.split(".")[1]) for name in self.lora)


class Reference:
    """latent: [1, C, 1, h, w], as the sampler's. mode: "cs" (character & style), "char", "style",
    or "duo" (one of two characters); a RoleSession's are "character" and "pose". target: a character's
    number, only over her region."""

    def __init__(self, latent, mode, strength=1.0, fidelity=1.0, target=None):
        self.latent, self.mode, self.target = latent, mode, target
        self.strength, self.fidelity = float(strength), float(fidelity)
        self.first = 0  # the first block that reads it


def has_image(value) -> bool:
    """A reference card's value holds an image: an array (UI), a path or base64 (API).
    Not `value == ""`: on an array that compares every pixel and raises."""
    return value is not None and not (isinstance(value, str) and not value)


def flatten(image) -> np.ndarray:
    """Any PIL image or array -> RGB array, with transparency flattened onto white.

    Character art often has no background, and a plain RGB conversion turns the
    transparent area black -- which the reference then faithfully transfers.
    """
    pil = image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image).astype(np.uint8))
    if pil.mode.startswith("I;16"):  # 16-bit greyscale: convert("RGB") clips it to near-white
        pil = Image.fromarray((np.asarray(pil, dtype=np.float32) / 257).astype(np.uint8))
    if pil.mode in ("RGBA", "LA", "PA") or "transparency" in pil.info:
        pil = Image.alpha_composite(Image.new("RGBA", pil.size, "white"), pil.convert("RGBA"))
    return np.asarray(pil.convert("RGB"))


def image_key(image: np.ndarray) -> str:
    image = np.ascontiguousarray(image)
    return hashlib.sha1(image.tobytes() + str(image.shape).encode()).hexdigest()


def modes(cards):
    """The adapter mode of each reference, from its (type, character number or None). References for two
    or more characters use the duo mode, which with her region on each won the blind test; on its own,
    without the regions, it mixes them up."""
    people = {target for kind, target in cards if kind != "Style"} - {None}
    return ["style" if kind == "Style" else "duo" if len(people) > 1 and target is not None
            else "char" if kind == "Character" else "cs" for kind, target in cards]


def resize(image: np.ndarray, megapixels: float = MEGAPIXELS) -> np.ndarray:
    """Shrunk to at most that many pixels, sides a multiple of 16 (latent patches)."""
    pil = Image.fromarray(np.asarray(image).astype(np.uint8)).convert("RGB")
    scale = min(1.0, (megapixels * 1024**2 / (pil.width * pil.height)) ** 0.5)
    return np.array(pil.resize(tuple(max(16, int(side * scale) // 16 * 16) for side in pil.size), Image.Resampling.LANCZOS))


# -------------------------------------------------------------------------- attention
def _fused(q, k, v):
    """Fused attention and its log-sum-exp: [B, H, S, D], [B, H, S, 1], both float32."""
    try:
        out, lse = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, False, False)[:2]
    except (RuntimeError, AttributeError):  # PyTorch for Windows is built without it
        if flash_attn_2_cuda is not None:  # the same kernel from its own package: as exact, 2 s faster per image
            out, lse = flash_attn_2_cuda.fwd(*(t.transpose(1, 2).contiguous() for t in (q, k, v)), None, None, 0.0,
                                             q.shape[-1] ** -0.5, False, -1, -1, 0.0, False, None)[:2]
            return out.transpose(1, 2).float(), lse.float()[..., None]
        out, lse = torch.ops.aten._scaled_dot_product_efficient_attention(q, k, v, None, True, 0.0, False)[:2]
    return out.float(), lse.float()[..., : q.shape[2], None]


def merged_attention(q, k, v, rows, groups):
    """Attention over the image's own keys, plus, in `rows` of the batch, the references'.
    q, k, v: [B, S, H, D]. groups: [(k [1, R, H, D], v, bias [rows, 1, S or 1, 1])]; the bias is
    added to the group's attention logits (-inf: not read)."""
    b, s, h, d = q.shape
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    sel = at(rows)
    spread = lambda t: t.to(q.dtype).transpose(1, 2).expand(len(rows), -1, -1, -1)  # noqa: E731
    if q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
        out, lse = _fused(q, k, v)
        qs, parts = q[sel], [(out[sel], lse[sel])]
        for kr, vr, bias in groups:
            o, l = _fused(qs, spread(kr), spread(vr))
            parts.append((o, l + bias.float()))
        top = torch.stack([l for _, l in parts]).amax(0)
        num = den = 0.0
        for o, l in parts:
            w = torch.exp(l - top)
            num, den = num + w * o, den + w
        out = out.clone()
        out[sel] = num / den
    else:  # the same thing as one masked attention; slower, for devices without the fused kernels
        out = F.scaled_dot_product_attention(q, k, v)
        mask = [torch.zeros(len(rows), 1, s, k.shape[2], device=q.device, dtype=q.dtype)]
        low = torch.finfo(q.dtype).min  # MPS turns -inf in a mask into NaN
        mask += [bias.to(q.dtype).clamp(min=low).expand(-1, -1, s, kr.shape[1]) for kr, _, bias in groups]
        keys = torch.cat([k[sel]] + [spread(g[0]) for g in groups], 2)
        values = torch.cat([v[sel]] + [spread(g[1]) for g in groups], 2)
        out = out.clone()
        out[sel] = F.scaled_dot_product_attention(q[sel], keys, values, attn_mask=torch.cat(mask, 3))
    return out.to(q.dtype).transpose(1, 2).reshape(b, s, h * d)


def _rope(pe, t, h, w):
    """Anima's rotary embedding (VideoRopePosition3DEmb) at given positions."""

    def rot(pos, theta, dims):
        angle = torch.outer(pos.float(), 1.0 / ((10000.0 * theta) ** dims.to(pos.device)))
        return torch.stack([angle.cos(), -angle.sin(), angle.sin(), angle.cos()], -1)

    emb = torch.cat([rot(t, pe.t_ntk_factor, pe.dim_temporal_range), rot(h, pe.h_ntk_factor, pe.dim_spatial_range),
                     rot(w, pe.w_ntk_factor, pe.dim_spatial_range)], -2)
    return emb.reshape(*emb.shape[:-1], 2, 2).float()


# ---------------------------------------------------------------------------- session
class Session:
    """The references of one sampling pass. context: the empty prompt's conditioning, which the
    reference pass reads. regions_key: where Character Prompts' RegionSession is in the options."""

    def __init__(self, adapter, references, context, regions_key=None):
        self.adapter, self.context, self.regions_key = adapter, context, regions_key
        self.references = list(references)
        used = {name for r in self.references for name in adapter.branches_for(r.mode)}
        self.target_branches = tuple(n for n in adapter.branches if n in used)
        self.cache = {}
        self._reset()

    def _reset(self):
        self.stream = None  # "ref" while a reference is read, "tgt" while the image is
        self.record = None  # the reference pass's k/v, by block
        self.groups = None  # [(reference, its k/v by block, bias)] the running call reads
        self.rows, self.branches = [], ()

    def clear(self):
        """Drops the reference k/v (~0.9 GB each at 1 MP) and the LoRAs' GPU copies."""
        self.cache.clear()
        self._reset()

    def _delta(self, weights, x):
        key = (id(weights[0]), x.device, x.dtype)
        if key not in self.cache:
            self.cache[key] = weights[0].to(x), weights[1].to(x)
        down, up = self.cache[key]
        return F.linear(F.linear(x, down), up) * weights[2]

    def _linear(self, original, streams, branches):
        def forward(x, *args, **kwargs):
            out = original(x, *args, **kwargs)
            if self.stream in streams:
                out = out + self._delta(streams[self.stream], x)
            for name in self.branches:
                if name not in branches or self.adapter.branches[name][0] != self.stream:
                    continue
                delta = self._delta(branches[name], x)
                if self.stream == "tgt" and len(self.rows) < len(delta):  # only where a reference is read
                    mask = torch.zeros(len(delta), device=delta.device, dtype=delta.dtype)
                    mask[self.rows] = 1
                    delta = delta * mask.view(-1, *[1] * (delta.ndim - 1))
                out = out + delta
            return out

        return forward

    def _self_attention(self, attn, original, index):
        def forward(x, context=None, rope_emb=None, transformer_options=None):
            options = transformer_options or {}
            groups = [(*kv[index], bias) for ref, kv, bias in self.groups or () if ref.first <= index]
            if self.record is None and not groups:
                return original(x, context, rope_emb=rope_emb, transformer_options=options)
            q, k, v = attn.compute_qkv(x, context, rope_emb=rope_emb)
            if self.record is not None:
                self.record.append((k, v))
                return attn.compute_attention(q, k, v, transformer_options=options)
            return attn.output_dropout(attn.output_proj(merged_attention(q, k, v, self.rows, groups)))

        return forward

    def _place(self, ref, own, image):
        """Where a reference's tokens sit: its own frame, then their rows and columns, centered on the image."""
        return self.adapter.ref_t, *(torch.arange(n) + round((side - n) / 2) for n, side in zip(own, image))

    @torch.inference_mode()
    def _read(self, dm, ref, x):
        """One reference through the model: its self-attentions' k/v, by block."""
        hidden, _, _ = dm.prepare_embedded_sequence(ref.latent.to(x), padding_mask=None)
        frame, *sides = self._place(ref, hidden.shape[2:4], [side // dm.patch_spatial for side in x.shape[-2:]])
        hh, ww = torch.meshgrid(*(side.to(x.device) for side in sides), indexing="ij")
        rope = _rope(dm.pos_embedder, torch.full_like(hh, frame).flatten(), hh.flatten(), ww.flatten())
        emb, adaln = dm.t_embedder[1](dm.t_embedder[0](torch.zeros(1, 1, device=x.device)).to(hidden.dtype))
        emb = dm.t_embedding_norm(emb)
        if self.adapter.mode_embed is not None:
            emb = emb + self.adapter.mode_embed[self.adapter.modes.index(ref.mode)].to(emb)[None, None]
        self.stream, self.record, self.branches = "ref", [], self.adapter.branches_for(ref.mode)
        hidden = hidden.float() if hidden.dtype == torch.float16 else hidden
        for block in dm.blocks:
            hidden = block(hidden, emb, self.context.to(x), rope_emb_L_1_1_D=rope.unsqueeze(1).unsqueeze(0),
                           adaln_lora_B_T_3D=adaln, extra_per_block_pos_emb=None, transformer_options={})
        kv, self.record = self.record, None
        return kv

    def bias(self, ref, rows, cond, regions, length, like):
        """log of how much each token of each row reads the reference; None when nothing does."""
        out = torch.tensor([math.log(ref.strength) if r in cond else
                            math.log(ref.strength * (1 - ref.fidelity)) if ref.fidelity < 1 else -math.inf for r in rows],
                           device=like.device, dtype=torch.float32).view(-1, 1, 1, 1)
        if ref.target is None:
            return out
        numbers = list(getattr(regions, "numbers", None) or [])
        weights = regions.weights(length, like.device, torch.float32) if ref.target in numbers else None
        return None if weights is None else out + weights[numbers.index(ref.target) + 1].clamp(min=0).log().view(1, 1, -1, 1)

    def _prepare(self, dm, x, options):
        cond, uncond = (list(options.get(k) or []) for k in ("cond_indices", "uncond_indices"))
        if len(cond) + len(uncond) != len(x):
            return  # unexpected batch layout: leave the pass untouched rather than guess
        self.rows = sorted(cond + uncond) if any(r.fidelity < 1 for r in self.references) else sorted(cond)
        if not self.rows:
            return
        size = tuple(x.shape[-2:])
        if self.cache.get("size") != size:
            self.cache["size"] = size
            self.cache["kv"] = None  # the old ones go before the new ones are made
            self.cache["kv"] = [self._read(dm, ref, x) for ref in self.references]
        length = x.shape[2] * math.prod(-(-side // dm.patch_spatial) for side in size)
        regions = options.get(self.regions_key)
        groups = [(ref, kv, self.bias(ref, self.rows, cond, regions, length, x)) for ref, kv in zip(self.references, self.cache["kv"])]
        self.groups = [g for g in groups if g[2] is not None]

    def patch(self, unet):
        """A clone of Forge's unet patcher that reads the references."""
        dm = unet.get_model_object("diffusion_model")
        if len(dm.blocks) != self.adapter.blocks:
            raise ValueError(f"SnapRef has weights for {self.adapter.blocks} blocks; this checkpoint has {len(dm.blocks)}")
        if len({r.mode == "style" for r in self.references}) > 1:
            for ref in self.references:
                ref.first = math.floor(STYLE_FROM * len(dm.blocks) + 0.5) if ref.mode == "style" else 0
        m = unet.clone()
        branched = {}
        for branch in self.target_branches:
            for name, weights in self.adapter.branches[branch][2].items():
                branched.setdefault(name, {})[branch] = weights
        # resolved before any is set: each wraps what's there now, a character LoRA's hook included
        targets = {f"diffusion_model.{name}.forward": (self.adapter.lora.get(name, {}), branched.get(name, {}))
                   for name in [*self.adapter.lora, *(n for n in branched if n not in self.adapter.lora)]}
        for attr, (streams, branches) in targets.items():
            m.add_object_patch(attr, self._linear(m.get_model_object(attr), streams, branches))
        for index, block in enumerate(dm.blocks):
            attr = f"diffusion_model.blocks.{index}.self_attn.forward"
            m.add_object_patch(attr, self._self_attention(block.self_attn, m.get_model_object(attr), index))
        original = m.get_model_object("diffusion_model.forward")

        def forward(x, timesteps, context, padding_mask=None, **kwargs):
            options = kwargs.get("transformer_options") or {}
            if options.get(KEY) is not self:
                return original(x, timesteps, context, padding_mask=padding_mask, **kwargs)
            try:
                self._prepare(dm, x, options)
                self.stream, self.branches = "tgt", self.target_branches if self.groups else ()
                return original(x, timesteps, context, padding_mask=padding_mask, **kwargs)
            finally:
                self._reset()

        m.add_object_patch("diffusion_model.forward", forward)
        m.set_transformer_option(KEY, self)
        size = torch.empty((), dtype=unet.model.computation_dtype).element_size()
        tokens = sum(math.prod(r.latent.shape[-2:]) // dm.patch_spatial**2 for r in self.references)
        loras = [w for s in self.adapter.lora.values() for w in s.values()]
        loras += [w for b in self.target_branches for w in self.adapter.branches[b][2].values()]
        m.add_extra_preserved_memory_during_sampling(
            size * (2 * (len(dm.blocks) + 1) * tokens * dm.blocks[0].x_dim + sum(d.numel() + u.numel() for d, u, _ in loras)))
        return m


class RoleSession(Session):
    """Characters' references and a pose picture, for a RoleAdapter (placed as its author does)."""

    def _place(self, ref, own, image):
        if ref.mode == "pose":  # stretched over the whole image
            return 20, *((torch.arange(n) + 0.5) * (side / n) - 0.5 for n, side in zip(own, image))
        return 10, *(torch.arange(n) + side // 2 - n // 2 for n, side in zip(own, image))


def pose_first(unet, pose, then, early):
    """unet, with both sessions patched in: `pose` reads while early(), `then` (or nothing) after it."""
    original = unet.get_model_object("diffusion_model.forward")

    def forward(x, timesteps, context, *args, transformer_options=None, **kwargs):
        now = pose if early() else then
        if now is not pose:
            pose.clear()  # done for this image: its k/v off the GPU
        return original(x, timesteps, context, *args, transformer_options={**(transformer_options or {}), KEY: now}, **kwargs)

    unet.add_object_patch("diffusion_model.forward", forward)
    return unet
