# ComfyUI-CNP-CropChopAndPaste

This package provides two ComfyUI nodes for mask-driven region processing. CNP Crop extracts a region of an image or image sequence that is defined by a mask, in a geometry suitable for downstream models, and records all extraction parameters in a pipe data structure. CNP Paste uses that pipe to composite the processed region back onto the original image at its exact position. Together they allow external image or video models to operate on a reduced region without manual bookkeeping of position, size, or alignment.

## CNP Crop

CNP Crop accepts an image batch and a corresponding mask batch. A mask batch of size one is applied to all frames. Masks whose resolution differs from the image are rescaled to image resolution before processing.

**Crop mode** positions the crop box at the bounding box of the mask. `padding_mode` selects whether `padding_pixels` (absolute) or `padding_percent` (relative to the bounding-box diagonal) defines the margin, and `padding_direction` restricts that margin to one axis. `aspect_mode` and `aspect_custom` extend the box to a fixed aspect ratio; the area beyond the image boundary is filled according to `padding_color` (black, white, gray, or a custom hex or RGB value), while the mask remains zero there. `divisible_by` rounds all output dimensions to a multiple of the selected value. `resize_enabled` with `longer_side` rescales the crop so that its longest side matches the target.

**Chop mode** does not crop around the mask. It places a single cut line at the mask edge facing the direction given by `cut_side`, and the crop extends from that line to the opposite image edge. `invert_cut` selects the other side of the same line as the crop. The output mask is white within the masked region and black elsewhere, which makes it directly usable as an inpainting or outpainting mask. In this mode `aspect_mode` has no effect; `divisible_by` shortens the box at the image-edge side only, so the mask-side edge remains pixel-exact.

**Batch behaviour** is controlled by `batch_box`: `per_frame` evaluates each frame individually, `union` uses one box covering all frames, and `reference_fixed` or `reference_follow` derive the box from the frame selected by `reference_frame`. Crops of differing sizes within a batch are padded so the batch can be stacked. The `preview_frame` output returns the crop of a single frame for inspection.

## CNP Paste

CNP Paste reassembles the processed images with the original. `mask_grow` enlarges (positive values) or shrinks (negative values) the blend mask, and `mask_blur` softens its edge; the default values 0, 0 preserve the original mask. The following corrections are applied automatically: incoming images whose size changed between crop and paste are restored to the recorded crop size, batch-uniformization padding is removed exactly, batch sizes that differ keep the first matching number of frames, and paste regions exceeding the image bounds are clipped.

## Installation

Via ComfyUI Manager: search for "CNP CropChopAndPaste". Manually:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/dapa5900/ComfyUI-CNP-CropChopAndPaste.git
```

Saved workflows remain compatible across versions; widgets introduced in later versions take default values that reproduce the previous behaviour.

## License

MIT
