"""Process-wide state for Precise Reference: the adapters and the encoded-reference cache.

It lives in a lib module (imported once, cached in sys.modules) rather than in the script,
which Forge re-executes on every Reload UI -- that would leave the old adapter (~0.8 GB)
alive next to a fresh copy.
"""

import os

import torch

from modules.paths import models_path

from lib_stagehand.snapref import MEGAPIXELS, Adapter, RoleAdapter, image_key, resize

ADAPTER_DIR = os.path.join(models_path, "precise_reference")
ADAPTER_FILE = "snapref_v3.safetensors"
POSE_FILE = "anima-role-ref-kv-v3.1.safetensors"

_adapters = {}
_latents = {}


def _load(kind, file, what):
    if file not in _adapters:
        path = os.path.join(ADAPTER_DIR, file)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{what} needs {file} in {ADAPTER_DIR} -- see the extension's README")
        _adapters[file] = kind(path)
    return _adapters[file]


def adapter() -> Adapter:
    """The SnapRef adapter (CPU), loaded on first use."""
    return _load(Adapter, ADAPTER_FILE, "Precise Reference")


def pose_adapter() -> RoleAdapter:
    """Role Ref KV, for pose pictures (CPU), loaded on first use."""
    return _load(RoleAdapter, POSE_FILE, "a Pose reference")


@torch.inference_mode()
def reference_latent(image, vae, megapixels=MEGAPIXELS) -> torch.Tensor:
    """A reference (flattened RGB array) as the sampler's latent, cached (16 most recent)."""
    key = image_key(image), megapixels
    if key not in _latents:
        pixels = torch.from_numpy(resize(image, megapixels)).float().div(255.0).unsqueeze(0)
        latent = vae.first_stage_model.process_in(vae.encode(pixels)).detach().cpu()
        if len(_latents) >= 16:
            _latents.pop(next(iter(_latents)))
        _latents[key] = latent.unsqueeze(2) if latent.ndim == 4 else latent
    return _latents[key]
