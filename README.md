# ComfyUI-CNP-CropChopAndPaste

This package provides two ComfyUI nodes for mask-driven region processing. CNP Crop extracts a region of an image or image sequence that is defined by a mask, in a geometry suitable for downstream models, and records all extraction parameters in a pipe data structure. CNP Paste uses that pipe to composite the processed region back onto the original image at its exact position. Together they allow external image or video models to operate on a reduced region without manual bookkeeping of position, size, or alignment.

## CNP Crop

CNP Crop accepts an image batch and a corresponding mask batch. A mask batch of size one is applied to all frames. Masks whose resolution differs from the image are rescaled to image resolution before processing. The `mode` widget selects the working mode (Crop or Chop).

**Crop mode** positions the crop box at the bounding box of the mask. `padding_unit` selects whether `padding_pixels` (absolute) or `padding_percent` (relative to the bounding-box diagonal) defines the margin, and `padding_direction` restricts that margin to one axis. `aspect` and `aspect_custom` extend the box to a fixed aspect ratio; the extended box is shifted into real image content wherever the target dimension fits, so the image is only expanded beyond its border when the aspect box exceeds the image itself — the overflowing area is then filled according to `fill_color` (black, white or gray; default gray), while the mask remains zero there. Box coordinates are internally rounded so all output dimensions are even.

**Chop mode** does not crop around the mask. It places a single cut line at the mask edge facing the direction given by `chop_direction`, and the crop extends from that line to the opposite image edge. `chop_invert` selects the other side of the same line as the crop. In this mode the `cropped_mask` output describes the removed area: it covers the whole original image and is white exactly where the image was chopped away, black everywhere else — directly usable as an inpainting or outpainting mask against the original frame. It is scaled with the same factor as the crop, so cropped image and mask always share one coordinate system. With `chop_fill` enabled the cropped image keeps the full original frame as well: the cut-away area is filled with the selected `fill_color` and the output mask is white exactly there, so an inpainting model regenerates that region while the photographic part stays untouched and is reassembled by CNP Paste. Regardless of `chop_fill`, the kept side of the chop ends up at exactly the same output dimensions; the fill merely extends the frame around it. In this mode `aspect` has no effect; the cut box is trimmed to even dimensions at the image-edge side only, so the mask-side edge remains pixel-exact.

**Resize** is off by default, in which case the crop passes through pixel-exact at its box dimensions. With `resize` enabled, `resize_mode` chooses the target, always measured on the kept region: in Crop mode the crop box; in Chop mode the kept side of the cut (even with `chop_fill`, so the kept area gets the identical output size in both variants and the fill only extends the frame). `longer_side` scales so the longest side of that region reaches `resize_longer_side`; `megapixels` scales so its area approaches `resize_megapixels` million pixels while preserving the aspect ratio. The mask outputs follow the same scale. `resize_divisible_by` rounds the resized dimensions to a multiple of the selected value.

**Batch behaviour** is controlled by `batch_box`: `per_frame` evaluates each frame individually, `union` uses one box covering all frames, and `reference_fixed` or `reference_follow` derive the box from the frame selected by `batch_reference`. Crops of differing sizes within a batch are padded so the batch can be stacked. The `preview_frame` output returns the crop of a single frame for inspection; `batch_reference` doubles as the frame picker.

## CNP Paste

CNP Paste reassembles the processed images with the original. `mask_mode` selects the blend mask from the pipe: `auto` (default) replaces the entire cropped area in Chop mode and blends with the segmentation mask in Crop mode; `source` forces the segmentation mask (in Chop mode only the originally masked pixels are replaced). `mask_grow` enlarges (positive values) or shrinks (negative values) the selected blend mask, and `mask_blur` softens its edge; the default values 0, 0 preserve it unchanged. The following corrections are applied automatically: incoming images whose size changed between crop and paste are restored to the recorded crop size, batch-uniformization padding is removed exactly, batch sizes that differ keep the first matching number of frames, and paste regions exceeding the image bounds are clipped.

## Installation

This package is not published on the Comfy Registry, so the Manager's node search will not list it. Install it via its Git URL instead:

**ComfyUI Manager:** "Install via Git URL" →
`https://github.com/dapa5900/ComfyUI-CNP-CropChopAndPaste.git`

**Manual:**

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/dapa5900/ComfyUI-CNP-CropChopAndPaste.git
```

Saved workflows remain compatible across versions; widgets introduced in later versions take default values that reproduce the previous behaviour.

## License

MIT
