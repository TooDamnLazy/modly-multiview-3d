# MultiView 3D

Turn multi-angle character sheets into 3D models with no blind spots. Uses **Tencent [Hunyuan3D-2mv](https://huggingface.co/tencent/Hunyuan3D-2mv)** (shape-only).

Supply a **Front** image plus optional **Back**, **Left**, and **Right** views to eliminate unseen-backside hallucinations (bumps, seams, and flattened backs) that happen with single-image 3D generators.

## Features
- **Front / Back / Left / Right views:** Uses Modly's main upload dropzone for **Front** and native image file pickers (`picker_intent: "image"`) for optional **Back / Left / Right** views.
- **Two variants built in:**
  - `standard` (`hunyuan3d-dit-v2-mv`, ~30 steps, cleanest geometry)
  - `turbo` (`hunyuan3d-dit-v2-mv-turbo`, ~5 steps, fastest previews)
- **Hardware-friendly defaults:** Runs in **~6–10 GB VRAM** (`fp16`, `octree_resolution=320`, `num_chunks=8000`) with automatic **CUDA 11.8** selection for older Pascal/Maxwell GPUs (e.g., GTX 1080 Ti), **CUDA 12.4** for Ampere+ GPUs, and **CPU fallback**.
- **Automatic background removal:** Strips opaque backgrounds with `rembg` and centers each view on a square RGBA canvas (toggleable).

## Requirements
- **GPU (recommended):** NVIDIA GPU with **≥ 8 GB VRAM** (tested on GTX 1080 Ti 11 GB, `sm_61`).
- **CPU fallback:** Supported (significantly slower).
- **Python:** Python `3.10`–`3.11` (uses Modly's embedded Python when installed by Modly).
- **Disk:** ~6–10 GB for venv + cached HuggingFace weights (`tencent/Hunyuan3D-2mv`).

## Installation

### Inside Modly (once listed / from Git URL)
Install via Modly's extension manager using this repository URL:
```
https://github.com/TooDamnLazy/modly-multiview-3d
```

### Manual install
```bash
git clone https://github.com/TooDamnLazy/modly-multiview-3d.git hunyuan3d-2mv
cd hunyuan3d-2mv
python setup.py
```
Copy or move the folder into your Modly `extensions/` directory and restart Modly.

## Tips for Best Results
- **Use smoothly shaded renders** (clean neutral background, **no ground shadow**). Flat posterized/cel-shaded images remove curvature cues and make geometry reconstruction harder.
- **Save color reduction for after generation** (e.g., paint in Blender for multi-color 3D printing).
- If you hit VRAM limits, lower `Octree Resolution` (`256`) or `Chunk Size` (`4000`).

## Parameters
| Parameter | Default | Description |
| --- | --- | --- |
| Primary Image | *(required)* | Front view image |
| `Back View` | `""` | Optional back view image (native image picker) |
| `Left View` | `""` | Optional left side view image (native image picker) |
| `Right View` | `""` | Optional right side view image (native image picker) |
| `Model Variant` | `standard` | `standard` (30 steps) or `turbo` (5 steps) |
| `Inference Steps` | `30` | Diffusion steps |
| `CFG Scale` | `5.0` | Classifier-free guidance scale |
| `Octree Resolution` | `320` | Marching cubes grid resolution |
| `Chunk Size` | `8000` | SDF query chunk size (lower = less VRAM) |
| `Foreground Ratio` | `0.85` | Subject fill ratio on centered square canvas |
| `Auto Remove Background` | `true` | Run `rembg` when input lacks transparency |
| `Seed` | `42` | Reproducibility seed (`-1` for random) |

## License & Attribution
- Extension code: [MIT License](LICENSE).
- Underlying model & `hy3dgen`: Tencent [Hunyuan3D-2](https://github.com/Tencent/Hunyuan3D-2) / [Hunyuan3D-2mv](https://huggingface.co/tencent/Hunyuan3D-2mv) — review its license before commercial use.
