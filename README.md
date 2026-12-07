# ComfyUI-CNP-CropAndPaste

Two custom nodes for ComfyUI that let you crop images to mask bounding boxes and paste them back with alpha blending — handy for inpainting workflows, object isolation, and compositing.

## Nodes

- **CNP Crop** — Crops an image (or a whole video frame batch) to the mask's bounding box. Supports pixel and percent-based padding, optional resize to a target longer side, and divisible-by centering. Batch box modes: `per_frame` (each frame its own box), `union` (one fixed box covering all frames), `reference_fixed` / `reference_follow` (fixed box size from a chosen `reference_frame`, position static or following each frame's mask). Aspect ratio enforcement (`square`, `4:3`, `16:9`, custom `W:H`, …) grows the box to the target ratio, padding beyond image bounds with black/mask 0. A batch of 1 mask is broadcast to all frames; mixed crop sizes are padded so the output batch always stacks.
- **CNP Paste** — Composites the cropped image back onto the original canvas using mask-based alpha blending. Maps each batch item to its own original frame and crop box (past even when the box overflows image bounds). Supports post-paste mask adjustment: `mask_grow` (positive expands, negative shrinks the mask), `mask_blur` (feathering), and `adjust_device` (`auto`/`cpu`/`cuda`) for the grow operation. `0, 0` keeps the original hard mask. Batch-1 pipes are broadcast; upstream batch mismatches report a clear error.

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
