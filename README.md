
<div align="center">
<img width="705" height="500" alt="ComfyUI-uit-hidream-o1_banner_silver_ratio" src="images/ComfyUI-uit-hidream-o1_banner_21_9_new_photoreal.png">
</div>

# ComfyUI-uit-hidream-o1

Single sampling node (**UIT Sampler**) for [HiDream-O1-Image](https://github.com/HiDream-ai/HiDream-O1-Image) .

<div align="center">

https://github.com/user-attachments/assets/7fdd117d-f95f-4cdd-ab93-aa55e654f268

</div>

<div align="center">
  
[Watch the high-resolution version on YouTube](https://www.youtube.com/watch?v=SXOupdTmkpo)

</div>

## Features

### UIT Sampler

- Single node covering the full generation pipeline for UiT model.
- img2img support — input images are automatically rescaled to 4 MP via Lanczos
- Up to 2 reference images attachable to conditioning
- `step_images` output — all intermediate denoising steps in one batch tensor

## Models

- [HiDream-O1-Image_clear_v2 (Finetuned model for clear outputs)](https://huggingface.co/easygoing0114/HiDream-O1-Image_clear_v2) (Recomended)
- [HiDream-O1-Image_clear_v1 (Finetuned model for clear outputs)](https://huggingface.co/easygoing0114/HiDream-O1-Image_clear_v1)
- [Comfy-Org](https://huggingface.co/Comfy-Org/HiDream-O1-Image/tree/main/checkpoints)
- [HiDream-O1-Image (Official)](https://huggingface.co/HiDream-ai/HiDream-O1-Image)
- [HiDream-O1-Image-Dev (Official)](https://huggingface.co/HiDream-ai/HiDream-O1-Image-Dev)
- [HiDream-O1-Image-Dev-2604 (Official)](https://huggingface.co/HiDream-ai/HiDream-O1-Image-Dev-2604)

## ComfyUI Workflow

### Text to Image

<div align="center">
<img width="400" height="400" alt="cat_sleeping_photo" src="images/cat_sleeping_photo.png">
</div>

<div align="center">
<img alt="hidream-o1-t2i_workflow_20260520" src="images/uit-hidream-o1-t2i_20260520.png" width="800">
</div>

### Image to Image

<div align="center">
<img width="400" height="400" alt="cat_sleeping_photo" src="images/cat_sleeping_anime.png">
</div>

<div align="center">
<img alt="hidream-o1-i2i_workflow_20260520" src="images/uit-hidream-o1-i2i_20260520.png" width="800">
</div>

### Image Edit

<div align="center">
<img width="400" height="400" alt="cat_sleeping_fireplace" src="images/cat_sleeping_fireplace.png" width="800">
</div>

<div align="center">
<img alt="hidream-o1-edit_workflow_20260520" src="images/uit-hidream-o1-edit_20260520.png" width="800">
</div>

These images contain ComfyUI workflow.

### UIT Sampler

**Category:** `sampling/uit`

### Inputs

| Name | Type | Required | Description |
|---|---|---|---|
| `model` | MODEL | required | HiDream-O1 model loaded via Load Checkpoint |
| `clip` | CLIP | required | CLIP / text encoder (dummy connection) |
| `vae` | VAE | required | VAE (dummy connection) |
| `input_image` | IMAGE | optional | Source image for img2img; auto-rescaled to 4 MP |
| `reference_image1` | IMAGE | optional | Reference image 1 |
| `reference_image2` | IMAGE | optional | Reference image 2 |
| `positive_prompt` | STRING | optional | Positive text prompt |
| `negative_prompt` | STRING | optional | Negative text prompt (has no effect when `cfg` is `1.0`) |

**HiDream-O1 does not use an external VAE or CLIP**, but due to the specifications of ComfyUI, a dummy connection is required.

### Settings

| Name | Type | Default | Description |
|---|---|---|---|
| `width` | INT | `2048` | Output width in pixels (ignored when `input_image` is connected) |
| `height` | INT | `2048` | Output height in pixels (ignored when `input_image` is connected) |
| `seed` | INT | `0` | Random seed |
| `cfg` | FLOAT | `1.0` | Classifier-free guidance scale. At the default of `1.0`, `negative_prompt` is disabled |
| `sampler` | ENUM | `euler` | Sampler name |
| `scheduler` | ENUM | `normal` | Scheduler name |
| `steps` | INT | `12` | Number of sampling steps |
| `denoise` | FLOAT | `1.0` | Denoising strength (1.0 = full generation) |
| `noise_scale` | FLOAT | `7.6` | Noise scale — official reference values: base `8.0`, dev `7.5` |

**Default resolution** is 2048×2048 (4 MP), matching the HiDream-O1 training resolution. When `input_image` is connected, the resolution is derived from the rescaled image.

**Negative prompt and cfg:** The default `cfg` is `1.0`. At `cfg` = `1.0`, classifier-free guidance is not applied, so `negative_prompt` is disabled and has no effect on the result. Set `cfg` above `1.0` to make `negative_prompt` take effect.

### Outputs

| Name | Type | Description |
|---|---|---|
| `image` | IMAGE | Final generated image |
| `step_images` | IMAGE | All intermediate step images stacked into one batch |

---

## Installation

### Install via Nodes Manager

<div align="center">
<img alt="uit-hidream-o1-search-node-manager" src="images/uit-hidream-o1-search-node-manager_with_box.png" width="800" height="500">
</div>

### Manual Install

1. Clone this repository into your ComfyUI `custom_nodes` folder:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/easygoing0114/ComfyUI-uit-hidream-o1.git
```

2. Restart ComfyUI. The **UIT Sampler** node should now appear in the node search under `sampling/uit`.

---

## Tips

- HiDream-O1-Image and UiT architecture: [English](https://www.ai-image-journey.com/2026/05/hidream-o1-image.html) | [Japanese](https://note.com/ai_image_journey/n/nc088edc43d6d)
- Image Generative AI model License: [English](https://www.ai-image-journey.com/2025/09/ai-model-license.html) | [Japanese](https://note.com/ai_image_journey/n/n1083339913df)

---

## License

This project is licensed under the [MIT License](LICENSE).

---

## Update History

### 2026.11.19 (v0.3.2)

- Set the default `cfg` to `1.0` and the default `noise_scale` to `7.6`. Documented that `negative_prompt` is disabled when `cfg` is `1.0`.

### 2026.7.28 (v0.3.0)

- Migrated to the comfyui v3 schema.

### 2026.5.23 (v0.2.0)

- Fixed minor issues.

### 2026.5.20 (v0.1.1)

- Fixed an issue where `reference_image` was also applied to `negative_cond`.

### 2026.5.19 (v0.0.3)

- Initial release: UIT Sampler for HiDream-O1-Image
