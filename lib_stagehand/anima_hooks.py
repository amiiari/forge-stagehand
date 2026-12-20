"""The one place Anima's cross-attention gets wrapped, for Character Prompts.

backend/nn/anima.py dispatches no attention patches, so SelfCrossAttention.forward and
Block.forward are wrapped at import time instead of editing the fork. (Precise Reference
works on the self-attention, through Forge's object patches: snapref.py.)

Sessions travel in transformer_options; a cross-attention without one runs the original.
This module is imported once (sys.modules), so a Reload UI can't stack the wrappers.
The Block wrapper also makes a pass's per-character LoRAs (region_lora) current while the
block runs: its Linears read them from there.
"""

from backend.nn import anima as anima_nn

from lib_stagehand import region_lora

REGIONS_KEY = "nai_character_regions"


def install() -> None:
    original_forward = anima_nn.SelfCrossAttention.forward
    if not getattr(original_forward, "_nai_hooked", False):

        def forward(self, x, context=None, rope_emb=None, transformer_options={}):
            options = transformer_options or {}
            regions = options.get(REGIONS_KEY)
            if self.is_SelfAttn or context is None or regions is None:
                return original_forward(self, x, context, rope_emb, transformer_options)
            q, k, v = self.compute_qkv(x, context, rope_emb=rope_emb)
            return regions.attend(self, q, k, v, context, options)

        forward._nai_hooked = True
        anima_nn.SelfCrossAttention.forward = forward

    original_block = anima_nn.Block.forward
    if not getattr(original_block, "_nai_hooked", False):

        def block_forward(self, x, emb, *args, **kwargs):
            region_lora.current = (kwargs.get("transformer_options") or {}).get(region_lora.KEY)
            try:
                return original_block(self, x, emb, *args, **kwargs)
            finally:
                region_lora.current = None

        block_forward._nai_hooked = True
        anima_nn.Block.forward = block_forward


def hook_blocks(diffusion_model) -> list:
    """Anima's DiT blocks, their Linears ready for per-character LoRAs; [] for another model."""
    blocks = [m for m in diffusion_model.modules() if isinstance(m, anima_nn.Block)] if diffusion_model is not None else []
    for block in blocks:
        region_lora.hook_linears(block)
    return blocks
