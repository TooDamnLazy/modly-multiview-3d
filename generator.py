"""Modly generator extension for Tencent Hunyuan3D-2mv (multi-view shape-only).

Primary uploaded image is the Front view. Optional Back / Left / Right views
are selected via the native image file picker fields (`picker_intent: "image"`).
"""

from __future__ import annotations

import io
import os
import random
import threading
import time
import uuid
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np
from PIL import Image

from services.generators.base import (
    BaseGenerator,
    release_cuda_cache,
    select_device,
    select_dtype,
)

REPO_ID = "tencent/Hunyuan3D-2mv"
SUBFOLDERS = {
    "standard": "hunyuan3d-dit-v2-mv",
    "turbo": "hunyuan3d-dit-v2-mv-turbo",
}


def _prepare_view(
    img: Image.Image,
    remove_bg: bool = True,
    padding_ratio: float = 0.85,
) -> Image.Image:
    """Optionally remove background and center subject in a square RGBA canvas."""
    img = img.convert("RGBA")

    if remove_bg:
        alpha = np.array(img.getchannel("A"))
        has_alpha = (alpha < 245).mean() > 0.02
        if not has_alpha:
            from rembg import remove

            img = remove(img).convert("RGBA")

    alpha_np = np.array(img.getchannel("A"))
    ys, xs = np.where(alpha_np > 16)
    if len(xs) > 0 and len(ys) > 0:
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        crop = img.crop((x0, y0, x1, y1))
        cw, ch = crop.size
        ratio = max(min(float(padding_ratio), 0.98), 0.5)
        side = int(max(cw, ch) / ratio)
        canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
        canvas.paste(crop, ((side - cw) // 2, (side - ch) // 2), crop)
        img = canvas

    return img


class Hunyuan3D2MVGenerator(BaseGenerator):
    """Multi-view image-to-3D shape generator backed by Tencent Hunyuan3D-2mv."""

    MODEL_ID = "hunyuan3d-2mv/generate"

    def __init__(self, models_dir: Path, outputs_dir: Path) -> None:
        super().__init__(models_dir, outputs_dir)
        self._device_kind = "cpu"
        self._loaded_variant: Optional[str] = None

    def _load_variant(self, variant: str) -> None:
        import torch
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

        variant = variant if variant in SUBFOLDERS else "standard"
        if self._model is not None and self._loaded_variant == variant:
            return

        if self._model is not None:
            self.unload()

        self._device_kind = select_device()
        if self._device_kind == "mps":
            # Hunyuan3D-2mv is currently CUDA-primary with CPU fallback.
            self._device_kind = "cpu"
        dtype = select_dtype(self._device_kind)
        subfolder = SUBFOLDERS[variant]

        if self._device_kind == "cuda":
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

        print(f"[Hunyuan3D2MVGenerator] Loading {REPO_ID}/{subfolder} on {self._device_kind} ({dtype})")
        pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            REPO_ID,
            subfolder=subfolder,
            variant="fp16" if dtype == torch.float16 else None,
            use_safetensors=True,
            device=self._device_kind,
        )
        if self._device_kind == "cuda":
            pipe.to(self._device_kind, dtype=dtype)

        self._model = pipe
        self._loaded_variant = variant

    def load(self) -> None:
        self._load_variant("standard")

    def unload(self) -> None:
        self._loaded_variant = None
        super().unload()
        release_cuda_cache(ignore_errors=True)

    def generate(
        self,
        image_bytes: bytes,
        params: dict,
        progress_cb: Optional[Callable[[int, str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Path:
        import torch

        variant = str(params.get("variant", "standard")).lower()
        if variant not in SUBFOLDERS:
            variant = "standard"

        default_steps = 5 if variant == "turbo" else 30
        num_steps = int(params.get("num_inference_steps", default_steps))
        guidance_scale = float(params.get("guidance_scale", 5.0))
        octree_resolution = int(params.get("octree_resolution", 320))
        num_chunks = int(params.get("num_chunks", 8000))
        padding_ratio = float(params.get("padding_ratio", 0.85))
        remove_bg = bool(params.get("remove_bg", True))
        seed = int(params.get("seed", 42))
        if seed < 0:
            seed = random.randint(0, 2**31 - 1)

        self._report(progress_cb, 5, "Preparing front view...")
        self._check_cancelled(cancel_event)

        views: Dict[str, Image.Image] = {}
        front_img = Image.open(io.BytesIO(image_bytes))
        views["front"] = _prepare_view(front_img, remove_bg=remove_bg, padding_ratio=padding_ratio)

        for key, param_name in (
            ("back", "back_image_path"),
            ("left", "left_image_path"),
            ("right", "right_image_path"),
        ):
            raw_path = str(params.get(param_name, "") or "").strip().strip('"').strip("'")
            if not raw_path:
                continue
            p = Path(raw_path).expanduser()
            if not p.is_file():
                raise FileNotFoundError(f"{key.title()} view image not found: {p}")
            self._report(progress_cb, 10, f"Preparing {key} view...")
            self._check_cancelled(cancel_event)
            views[key] = _prepare_view(Image.open(p), remove_bg=remove_bg, padding_ratio=padding_ratio)

        self._report(progress_cb, 20, f"Loading Hunyuan3D-2mv ({variant})...")
        self._load_variant(variant)
        self._check_cancelled(cancel_event)

        generator = torch.Generator(device=self._device_kind).manual_seed(seed)

        self._report(progress_cb, 30, f"Generating 3D shape from {list(views.keys())}...")
        result = self._model(
            image=views,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
            octree_resolution=octree_resolution,
            num_chunks=num_chunks,
            generator=generator,
            output_type="trimesh",
        )
        self._check_cancelled(cancel_event)

        mesh = result[0]
        self._report(progress_cb, 92, "Exporting GLB...")
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        name = f"{int(time.time())}_{uuid.uuid4().hex[:8]}_mv.glb"
        out_path = self.outputs_dir / name
        mesh.export(str(out_path))
        self._report(progress_cb, 100, "Done!")
        return out_path

    @staticmethod
    def _report(progress_cb: Optional[Callable[[int, str], None]], pct: int, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(pct, msg)

    def params_schema(self) -> list:
        if getattr(self, "_params_schema", None):
            return self._params_schema
        return [
            {"id": "back_image_path", "label": "Back View", "type": "string", "picker_intent": "image", "default": ""},
            {"id": "left_image_path", "label": "Left View", "type": "string", "picker_intent": "image", "default": ""},
            {"id": "right_image_path", "label": "Right View", "type": "string", "picker_intent": "image", "default": ""},
            {
                "id": "variant",
                "label": "Model Variant",
                "type": "select",
                "default": "standard",
                "options": [
                    {"value": "standard", "label": "Standard (30 steps, cleanest)"},
                    {"value": "turbo", "label": "Turbo (5 steps, fastest)"},
                ],
            },
            {"id": "num_inference_steps", "label": "Inference Steps", "type": "int", "default": 30, "min": 1, "max": 50},
            {"id": "guidance_scale", "label": "CFG Scale", "type": "float", "default": 5.0, "min": 0.0, "max": 15.0, "step": 0.5},
            {"id": "octree_resolution", "label": "Octree Resolution", "type": "int", "default": 320, "min": 128, "max": 512},
            {"id": "num_chunks", "label": "Chunk Size", "type": "int", "default": 8000, "min": 1000, "max": 32000},
            {"id": "padding_ratio", "label": "Foreground Ratio", "type": "float", "default": 0.85, "min": 0.5, "max": 0.98, "step": 0.05},
            {"id": "remove_bg", "label": "Auto Remove Background", "type": "bool", "default": True},
            {"id": "seed", "label": "Seed", "type": "int", "default": 42, "min": -1, "max": 2147483647},
        ]
