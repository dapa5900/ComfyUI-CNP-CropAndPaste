# ComfyUI Crop and Paste Nodes

Two nodes: `CNPCrop` (crops image to mask bbox + pipes metadata) and `CNPPaste` (composites cropped image back onto original using pipe). Batch-oriented: designed for video frame batches (N frames + N masks).

## Critical conventions

- **Node class name = registration key** in `NODE_CLASS_MAPPINGS`. Must match exactly.
- **PIPE dict** = `{"metadata": tensor[N, [x, y, w, h, nw, nh, pad_right, pad_bottom]], "original_images": tensor, "masks": tensor, "full_masks": tensor, "mode": "crop"|"chop"|"chop_fill"}` (since 0.12.0: `full_masks` = all-ones at crop size, `mode` drives Paste's `mask_mode=auto`).
  - `masks` stores the **cropped/resized** masks (one per batch item), **not** the original full-image masks.
  - `nw, nh` = actual crop output size per batch item **before** batch uniformization padding; `pad_right, pad_bottom` record how much uniformization padding was appended. CNPPaste always trims that padding exactly and rescales any off-size incoming crop (e.g. nano-Banana "2K" ≈ 2600 px, upscalers) back to `(nw, nh)` before the `(w, h)` resize.
  - `x, y` may be **negative or extend beyond the image** (aspect-mode overflow); CNPPaste clips the paste rect to canvas bounds.
  - Batch output is uniformized: smaller crops are edge-replicated (image) / zero-padded (mask) to batch max size — see `pad_to_size`.
- **Output slot order matters**: `RETURN_TYPES = ("IMAGE", "MASK", "PIPE", "IMAGE")`, names `(cropped_image, cropped_mask, pipe, preview_frame)`. ComfyUI links address outputs by slot index — never insert before the existing three. `preview_frame` = crop of frame `batch_reference` (index clamped to batch), captured **before** uniformization padding; it doubles as a frame picker in any box mode.
- **CNPPaste blend**: `crop_img * mask_exp + canvas * (1.0 - mask_exp)` where `mask_exp = mask.unsqueeze(-1).expand(-1, -1, 3)`.
- **Empty mask**: CNPCrop passes full image/mask through with metadata `[0, 0, W, H, W, H]` for single images; in multi-item batches an empty-mask frame uses the batch **union box** instead (keeps batch sizes bounded). In CNPPaste the all-zero mask makes the blend a no-op — there is **no** early continue there.
- **CNPPaste always resizes** `cropped_image` back to the original padded crop box `(w, h)` with LANCZOS (output may be any size), re-interpolates the mask to the actual resized shape, and slices channels to `:3` **before** the PIL conversion (`Image.fromarray(mode="RGB")` raises on 4-channel data).
- **Mask resolution mismatch**: CNPCrop rescales any mask whose `(H, W)` differs from the image (e.g. auto-masking on a downscaled copy) to image resolution via `interpolate(..., nearest)` — all bboxes/crops run in original image space. Requires matching aspect ratio, otherwise the stretch misaligns mask edges.
- **Batch broadcast**: in CNPCrop, a batch-1 mask/image is broadcast to the other batch; mismatched sizes (>1 vs >1) → `ValueError`. In CNPPaste, a pipe with 1 metadata entry is broadcast over the whole `cropped_image` batch; other mismatches keep the first `min(N_crop, N_meta)` items (fixed since 0.6.0 — video models like H3/Seedance emit extra trailing frames, e.g. 96 in → 97 out).

## CNPCrop batch box modes (`batch_box` widget)

- `per_frame` (default): each frame's own mask bbox → own box (legacy behavior).
- `union`: one fixed box (size and position) covering all frames' mask bboxes.
- `reference_fixed` / `reference_follow`: box from mask of frame `batch_reference` (0-based; empty reference mask → `ValueError`). `_fixed` keeps position, `_follow` re-centers the fixed-size box on each frame's mask center (clamped to image unless aspect mode allows overflow).
- Aspect ratio (`aspect` + `aspect_custom` "W:H", Crop mode only): dropdown is `["none", "1:1", "custom"]`, but `parse_aspect_ratio` still accepts legacy saved values (`"square"`, `"4:3"`, `"16:9"`, …). `enforce_aspect` grows the box to the target ratio (dims rounded **up** to GEOM_DIV, original box always contained). Since 0.12.1 the grown box is then **clamped per axis into the image whenever that dimension fits** (`w ≤ img_w → x1 ∈ [0, img_w-w]`, same for y) — real content wins, and overflow into `fill_color` (`gray` default / `black` / `white`, resolved by `_fill_rgb` into `self.padding_rgb`) only remains where the box exceeds the image. `extract_padded(img, msk, x1, y1, w, h, padding_rgb)` fills the image side; mask stays 0 so paste is unaffected. With `aspect="none"` the legacy clamp-to-bounds path is bit-identical.

## CNPPaste mask adjustment (`adjust_mask` helper)

- Widgets (order since 0.12.0): `mask_mode` dropdown `["auto","source"]` (default `auto`) right after `pipe`, then `mask_grow` (INT −256..256: positive = dilate via `max_pool2d`, negative = erode via `-max_pool2d(-m)`) and `mask_blur` (INT 0..256 Gaussian radius). `mask_mode=auto`: pipe mode `"chop"` blends with `pipe["full_masks"]` (whole crop area replaced), `"crop"`/`"chop_fill"` blend with `pipe["masks"]`; `source` always forces `pipe["masks"]`. Grow/blur apply to whichever mask was selected. Defaults `0, 0` = legacy hard-mask behavior. Advanced knobs (`adjust_device`, `on_batch_mismatch`, `resize_incoming`) exist as **function keyword defaults only** (`"auto"`, `"use_first"`, `"auto"`) for tests/internal calls — not exposed in the UI.
- Grow runs on CUDA when available, then returns to the input device — CPU and CUDA grow are bit-identical (4000² @ grow=64: ~9 s CPU vs ~17 ms CUDA). Blur stays PIL/CPU regardless.
- Applied **live at paste time** on `mask_resized_final` (final paste-box pixel size), grow before blur. Pipe is never modified — stateless, no accumulation across runs.
- Grow uses **two separable `max_pool2d` passes** (kernels `(1, 2r+1)` then `(2r+1, 1)`) — a single `(2r+1)²` kernel is O(k²)/pixel and pathologically slow at large radii (grow=64 on 1500²: ~60 s vs ~1 s separable). Result is bit-identical (square SE = Minkowski sum of the two bars).
- **Device discipline**: PIL roundtrips (`GaussianBlur`, crop resize) land on CPU — `adjust_mask` returns to the input device and `crop_img_resized` is moved to `canvas.device` before the blend. Never let mask and canvas tensors end up on different devices.
- Blur uses PIL `ImageFilter.GaussianBlur` — allowed here because soft values are the point; the "never PIL for masks" rule below applies only to **resizing**.

## Tensor shapes

| Type | Shape | dtype | Range |
|------|-------|-------|-------|
| IMAGE | (B, H, W, 3) or (H, W, 3) | float32 | [0, 1] |
| MASK | (B, H, W) or (H, W) | float32 | [0, 1] |
| PIPE metadata | (N, 8) | float32 | pixel coords + pad; coords may be negative (overflow) |

Always unsqueeze batch dim for uniform handling. Use `.permute(2,0,1)` for CHW conversion (no-resize path only).

## Padding and modes

- `mode` dropdown `["Crop","Chop"]` — the **first widget** after image/mask. All crop-specific families are grouped by prefix (`chop_*`, `padding_*`, `resize_*`, `aspect*`, `batch_*`). No frontend widget filtering since 0.12.0 (the bundled visibility script was removed; the frontend ignored `options.hide`).
- `padding_unit` dropdown: `"pixels"` (INT 0–1024) or `"percent"` (INT 0–100). Both INT widgets always present but only the active one is consumed.
- `padding_direction` dropdown: `"both"` (default, legacy), `"x_only"`, `"y_only"` — `_effective_padding` + `_axis_paddings` compute it once, then apply as `pad_x`/`pad_y` (0 on the skipped axis). Percent diagonal is still computed from the raw/union/reference bbox regardless of direction.
- Percent mode computes `round(bbox_diag * padding_percent / 100.0)` where `bbox_diag = sqrt(w² + h²)` (of the raw/union/reference bbox, before padding).
- **Chop** (`_chop_box`, only when `mode="Chop"`): a single cut line at the mask bbox edge facing `chop_direction` (`down`/`up`/`left`/`right`, default `down`), extended past the edge by the effective padding (`down`: `line = y_max + pad_y + 1`, `up`: `y_min - pad_y`, `left`: `x_min - pad_x`, `right`: `x_max + pad_x + 1`, clamped to image). The crop box spans from that line to the **opposite image edge**; `chop_invert` (bool) swaps which side of the line becomes the crop — the line never moves. Side table: `down` normal → crop above, invert → below; `up` normal → below, invert → above; `left` normal → right, invert → left; `right` normal → left, invert → right. `aspect` is ignored in Chop; boxes are always inside the image (no `extract_padded`). `_chop_box` always returns `(box, chopped_rect)`. `reference_follow` behaves like `reference_fixed` in Chop (edge-anchored boxes cannot re-center). Empty-mask passthrough unchanged.
- **Chop mask semantics** (0.11.0/0.11.1): in plain Chop the `cropped_mask` **output** is the removed-area mask — white inside `chopped_rect`, black elsewhere (including the masked object on the kept side), covering the whole original frame; with `resize` on it is nearest-rescaled by the **same scale** as the crop (`img_w·scale`, `img_h·scale`, rounded to `resize_divisible_by`) so image and mask share one coordinate system. `pipe["masks"]` keeps the container-sized blend mask (mask ∩ box, resized with the crop) so CNPPaste is unaffected. With `chop_fill` the two coincide. No new output slots — only what slot 1 (`cropped_mask`) emits in Chop mode changed; Crop mode is bit-identical.
- **`chop_fill`** (bool, Chop only): `_chop_box` always returns the kept-side box + `chopped_rect`; in fill mode the loop clones the full frame, paints the rect with `self.padding_rgb` (the `fill_color` widget) and sets `target_mask = 1` inside the rect (0 elsewhere, including the masked object on the kept side), then expands the pipe box to the whole image. The **kept side stays the resize basis** (`keep_w/keep_h`), so a filled output ends at `img_w·scale` — the kept area has exactly the same pixel size as in plain Chop. The pipe/paste path needs no changes (box = full image, blend mask = fill rect).

## GEOM_DIV and resize

- `CNPCrop.GEOM_DIV = 2` is the **internal, non-configurable** geometry rounding: bbox centering (`hw = max(2, round(half_w/2)*2)`), `enforce_aspect` and chop trimming all use it, so crop box dims are always even. With `resize` off the crop passes through pixel-exact (no interpolation at all).
- `resize` (BOOLEAN, default False). When on: `resize_mode` `["longer_side","megapixels"]`; the basis is always the **kept region** (`keep_w/keep_h` from the box; for Chop incl. chop_fill that is the kept side, not the full frame): `longer_side`: `scale = resize_longer_side / max(keep_w,keep_h)`; `megapixels`: `scale = sqrt(resize_megapixels·1e6 / (keep_w·keep_h))`. Then `nw/nh = max(div, round(box_dim·scale/div)*div)` with `div = int(resize_divisible_by)` (string dropdown `"2".."64"`, only consumed in the resize path). The plain-Chop removed-area mask is nearest-rescaled to `(img_h·scale, img_w·scale)` with the same div rounding.
- Batch uniformization: the image batch (+pipe masks, which share its size and the recorded `pad_right/pad_bottom`) and the `cropped_mask` batch are uniformized **independently** — in plain Chop the removed-area mask is larger than the crop.
- Clamp to image bounds after centering only when `aspect="none"`.

## Mask interpolation

**Always** `torch.nn.functional.interpolate(..., mode="nearest")` when **resizing** masks. Never PIL resize — it interpolates float values and corrupts binary masks.

## Image resize quality

Use `PIL.Image.Resampling.LANCZOS` when `resize=True`. Convert via `(tensor * 255).astype(np.uint8)` → PIL → `np.array(...) / 255.0` → tensor.

## Commands

```powershell
# Syntax check (no lint config committed); use the portable embedded python for anything importing torch
python -m py_compile nodes/crop_and_paste_nodes.py
python -m py_compile __init__.py

# Manual smoke tests: load module via importlib from a scratch script (nodes/ has no __init__.py),
# compare against `git show HEAD:nodes/crop_and_paste_nodes.py` for legacy bit-identity checks
& "C:\AITOOLS\COMFYUI\ComfyUI_windows_portable\python_embeded\python.exe" <test_script.py>
```

**No committed test suite** — verify manually in ComfyUI; scratch test scripts go to Temp. No `ruff`, `mypy`, or `pre-commit` config in `pyproject.toml`.

## Web assets

None since 0.12.0. A `web/cnp_visibility.js` frontend extension (conditional widget hiding via `widget.options.hide`) existed in 0.10.0–0.11.1 but had no effect in the user's ComfyUI frontend and caused node-size jumps; it was deleted along with `WEB_DIRECTORY` and the static route in `__init__.py`. Do not reintroduce widget hiding through `options.hide`.
