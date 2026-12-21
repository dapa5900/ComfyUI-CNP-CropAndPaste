# ComfyUI-CNP-CropChopAndPaste

Two nodes that take the manual work out of "cut a region out, let an AI redo it, put it back". **CNP Crop** cuts an image — or an entire video frame batch — down to the part defined by a mask, in the shape your model expects. It passes everything needed for reassembly along in a pipe. **CNP Paste** composites the generated result back onto the original canvas, aligned to the pixel, without asking you to re-enter any of the crop settings.

This is built around real inpainting pipelines: full-HD-plus frames, 96-frame videos, SAM masks that arrive at a different resolution, video models that emit one frame too many, and image models that silently change the crop size on the way through.

## CNP Crop

CNP Crop takes an image batch and a mask batch and produces the cropped region, the matching cropped mask, and a pipe (position, size and masks) for the later paste. A mask with a single entry is automatically broadcast over all frames, and masks detected at a different resolution than the image are rescaled so everything stays in original image space.

### Crop mode (default)

The classic behaviour: the crop box tightly wraps the mask's bounding box, plus optional padding in pixels or percent (percent is measured from the bbox diagonal, and can be restricted to one axis with `padding_direction`). The box can be grown to a fixed aspect ratio (`none` / `1:1` / custom `W:H`); if the grown box extends beyond the image, the extra area is filled — black by default, or white, mid-gray, or any color you enter (`padding_color_custom` accepts `#RRGGBB` or `r, g, b`). `divisible_by` keeps all dimensions clean multiples, and an optional resize maps the crop to a target longer side.

### Chop mode

Instead of a box around the mask, Chop draws a single cut line at the mask edge facing the chosen direction (`cut_side`: `down` / `up` / `left` / `right`) and crops from that line to the opposite image edge. With a head mask and `down`, everything above the chin becomes the container and everything below is cut away; switching `invert_cut` keeps the line exactly where it is and takes the other side instead — now you get everything below the chin while the head stays on the cut-away side. The output mask is always positive in the region that was chopped out and black everywhere else, so you can feed it straight into an inpainting or outpainting model. Padding applies at the cut line, `aspect_mode` is ignored, and `divisible_by` trims at the image edge so the mask-side edge stays pixel-exact.

### Video batches

For frame batches the box can follow each frame (`per_frame`), stay fixed over the whole batch (`union`, or `reference_fixed`/`reference_follow` based on a chosen `reference_frame`), and frames whose crops differ in size are padded so the batch always stacks. The `preview_frame` output returns the crop of any single frame — the `reference_frame` slider doubles as a frame picker, which makes eyeballing a 96-frame batch easy.

## CNP Paste

CNP Paste takes the generated images and the pipe from CNP Crop and blends them back onto the original canvas using the cropped mask. It has exactly two adjustments: `mask_grow` (dilate/erode, runs on the GPU when available) and `mask_blur` (feathering). Everything else is deliberate automation: crops whose size changed in between (an upscaler, or a "2K" image model that actually returns ~2600 px) are scaled back to the expected size, uniformization padding is trimmed away exactly, batches with surplus frames — video models like H3 or Seedance often emit 97 frames for 96 — keep the first min(crop, pipe) entries, and paste boxes that overflow the image bounds are clipped cleanly.

## Installation

**ComfyUI Manager:** search for "CNP CropChopAndPaste" and install.

**Manual:**
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/dapa5900/ComfyUI-CNP-CropChopAndPaste.git
```

Old workflows keep working across versions: widget values are stored by name, and every new widget loads with a default that reproduces the previous behaviour.

## License

MIT
