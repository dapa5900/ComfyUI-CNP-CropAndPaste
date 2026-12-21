# ComfyUI-CNP-CropAndPaste

Two custom nodes for ComfyUI that let you crop images to mask bounding boxes and paste them back with alpha blending — handy for inpainting workflows, object isolation, and compositing.

## Nodes

- **CNP Crop** — Crops an image (or a whole video frame batch) to the mask's bounding box. Two modes (`crop_mode`): **Crop** (default, classic) crops to mask bbox + padding; **Chop** cuts the image along a single line at the mask edge facing `cut_side` (`down` / `up` / `left` / `right`) and keeps everything from that line to the opposite image edge — e.g. `down` sends everything above the head-mask's chin to the container, `down` + `invert_cut` sends everything below instead (the cut-away side stays black in the output mask, the masked region is positive — directly usable for inpainting/outpainting). In Chop, `aspect_mode` is ignored and `divisible_by` trims at the image-edge side (mask edge stays exact). Supports pixel and percent-based padding, optionally restricted to one axis (`padding_direction`: `both` / `x_only` / `y_only`), optional resize to a target longer side, and divisible-by centering. Masks detected at a different resolution than the image are rescaled automatically. Batch box modes: `per_frame` (each frame its own box), `union` (one fixed box covering all frames), `reference_fixed` / `reference_follow` (fixed box size from a chosen `reference_frame`, position static or following each frame's mask; in Chop, follow behaves like fixed). Aspect ratio enforcement in Crop mode (`none` / `1:1` / custom `W:H`) grows the box to the target ratio, padding beyond image bounds with mask 0 and a configurable color (`padding_color`: `black` / `white` / `gray` / `custom`; `padding_color_custom` accepts `#RRGGBB` or `r, g, b` 0-255). Extra output `preview_frame`: the crop of the frame selected with the `reference_frame` slider (index clamped to the batch) as a single image. A batch of 1 mask is broadcast to all frames; mixed crop sizes are padded so the output batch always stacks.
- **CNP Paste** — Composites the cropped image back onto the original canvas using mask-based alpha blending. Widgets: the crop, the pipe, and two mask adjustments — `mask_grow` (positive expands, negative shrinks the mask) and `mask_blur` (feathering); `0, 0` keeps the original hard mask. Everything else is automatic: mask growing runs on the GPU when available, incoming crops whose size changed in between (e.g. nano-Banana "2K" ≈ 2600 px, upscalers) are scaled back to the crop size, batch mismatches keep the first min(cropped, pipe) frames (video models like H3/Seedance often emit extra trailing frames), and pasting works even when the crop box overflows image bounds.

## Installation

**ComfyUI Manager:**
1. Open ComfyUI Manager
2. Click "Install Custom Nodes"
3. Search for "CNP Crop And Paste"
4. Click Install

**Manual:**
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/dapa5900/ComfyUI-CNP-CropAndPaste.git
```

## License

MIT
