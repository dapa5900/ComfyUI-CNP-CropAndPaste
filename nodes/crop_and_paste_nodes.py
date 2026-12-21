import math
import torch
import numpy as np
from PIL import Image, ImageFilter


def find_bbox(mask):
    """Find bounding box of non-zero pixels in mask (H, W)."""
    if mask.dim() == 3:
        mask = mask.squeeze(0)
    non_zero = torch.nonzero(mask)
    if non_zero.shape[0] == 0:
        return None, None, None, None, 0, 0
    y_min, x_min = torch.min(non_zero, dim=0).values
    y_max, x_max = torch.max(non_zero, dim=0).values
    return (
        int(x_min),
        int(x_max),
        int(y_min),
        int(y_max),
        int(x_max - x_min + 1),
        int(y_max - y_min + 1),
    )


def adjust_mask(mask, grow, blur, grow_device=None):
    """Grow (dilate) / shrink (erode) by radius px, then Gaussian blur. Mask is (H, W) float [0, 1]. Output stays on input device."""
    if grow:
        m = mask.unsqueeze(0).unsqueeze(0)
        if grow_device is not None:
            m = m.to(grow_device)
        pad = abs(grow)
        for kernel, padding in (((1, 2 * pad + 1), (0, pad)), ((2 * pad + 1, 1), (pad, 0))):
            if grow > 0:
                m = torch.nn.functional.max_pool2d(m, kernel_size=kernel, stride=1, padding=padding)
            else:
                m = -torch.nn.functional.max_pool2d(-m, kernel_size=kernel, stride=1, padding=padding)
        mask = m.squeeze(0).squeeze(0).to(mask.device)
    if blur > 0:
        device = mask.device
        pil_mask = Image.fromarray((mask.cpu().numpy() * 255).astype(np.uint8), mode="L")
        pil_mask = pil_mask.filter(ImageFilter.GaussianBlur(radius=blur))
        mask = torch.tensor(np.array(pil_mask), dtype=torch.float32, device=device) / 255.0
    return mask


def parse_aspect_ratio(mode, custom):
    """Return width/height ratio float, or None for 'none'."""
    if mode == "none":
        return None
    if mode == "square":
        return 1.0
    text = custom if mode == "custom" else mode
    try:
        w, h = text.strip().lower().replace("x", ":").split(":")
        ratio = float(w) / float(h)
    except Exception:
        raise ValueError(f"CNPCrop: invalid aspect ratio '{text}', expected format like '16:9'")
    if not math.isfinite(ratio) or ratio <= 0:
        raise ValueError(f"CNPCrop: invalid aspect ratio '{text}'")
    return ratio


def round_up_div(value, div):
    return max(div, int(math.ceil(value / div)) * div)


def enforce_aspect(w, h, ratio, div):
    """Grow (w, h) minimally so that w/h == ratio (within div rounding) and both dims stay >= original."""
    L = max(w, h)
    if ratio >= 1.0:
        w2 = max(L, w)
        h2 = round_up_div(w2 / ratio, div)
        if h2 < h:
            h2 = round_up_div(h, div)
            w2 = round_up_div(h2 * ratio, div)
    else:
        h2 = max(L, h)
        w2 = round_up_div(h2 * ratio, div)
        if w2 < w:
            w2 = round_up_div(w, div)
            h2 = round_up_div(w2 / ratio, div)
    return w2, h2


def union_bbox(bboxes):
    """Union of (x_min, x_max, y_min, y_max, ...) tuples; None if all empty."""
    valid = [bb for bb in bboxes if bb[0] is not None]
    if not valid:
        return None
    x_min = min(bb[0] for bb in valid)
    x_max = max(bb[1] for bb in valid)
    y_min = min(bb[2] for bb in valid)
    y_max = max(bb[3] for bb in valid)
    return (x_min, x_max, y_min, y_max, x_max - x_min + 1, y_max - y_min + 1)


def extract_padded(img, msk, x1, y1, w, h, padding_rgb=(0.0, 0.0, 0.0)):
    """Extract (x1, y1, w, h) allowing overflow: image filled with padding_rgb, mask with 0 outside."""
    H, W = img.shape[0], img.shape[1]
    sx1, sy1 = max(0, x1), max(0, y1)
    sx2, sy2 = min(W, x1 + w), min(H, y1 + h)
    fill = torch.tensor(list(padding_rgb), dtype=img.dtype, device=img.device)
    out_img = fill.expand(h, w, img.shape[2]).clone()
    out_msk = torch.zeros(h, w, dtype=msk.dtype, device=msk.device)
    if sx2 > sx1 and sy2 > sy1:
        out_img[sy1 - y1:sy2 - y1, sx1 - x1:sx2 - x1] = img[sy1:sy2, sx1:sx2]
        out_msk[sy1 - y1:sy2 - y1, sx1 - x1:sx2 - x1] = msk[sy1:sy2, sx1:sx2]
    return out_img, out_msk


def pad_to_size(img, msk, OH, OW):
    """Pad crop to (OH, OW): image edge-replicated right/bottom, mask zero-padded."""
    h, w = img.shape[0], img.shape[1]
    if h == OH and w == OW:
        return img, msk
    out = img
    if w < OW:
        out = torch.cat([out, out[:, -1:, :].repeat(1, OW - w, 1)], dim=1)
    if h < OH:
        out = torch.cat([out, out[-1:, :, :].repeat(OH - h, 1, 1)], dim=0)
    om = torch.zeros(OH, OW, dtype=msk.dtype, device=msk.device)
    om[:h, :w] = msk
    return out, om


class CNPCrop:
    @classmethod
    def INPUT_TYPES(cls):
        div_options = ["2", "4", "8", "16", "32", "64"]
        return {
            "required": {
                "image": ("IMAGE",),
                "mask": ("MASK",),
                "padding_mode": (["pixels", "percent"], {"default": "pixels"}),
                "padding_pixels": ("INT", {"default": 0, "min": 0, "max": 1024, "step": 1}),
                "padding_percent": ("INT", {"default": 0, "min": 0, "max": 100, "step": 1}),
                "padding_direction": (["both", "x_only", "y_only"], {"default": "both"}),
                "resize_enabled": ("BOOLEAN", {"default": True}),
                "longer_side": (
                    "INT",
                    {"default": 1024, "min": 256, "max": 4096, "step": 2},
                ),
                "divisible_by": (div_options, {"default": "2"}),
                "crop_mode": (["Crop", "Chop"], {"default": "Crop"}),
                "cut_side": (["down", "up", "left", "right"], {"default": "down"}),
                "invert_cut": ("BOOLEAN", {"default": False}),
                "batch_box": (
                    ["per_frame", "union", "reference_fixed", "reference_follow"],
                    {"default": "per_frame"},
                ),
                "reference_frame": ("INT", {"default": 0, "min": 0, "max": 1024, "step": 1}),
                "aspect_mode": (
                    ["none", "1:1", "custom"],
                    {"default": "none"},
                ),
                "aspect_custom": ("STRING", {"default": "1:1", "multiline": False}),
                "padding_color": (["black", "white", "gray", "custom"], {"default": "black"}),
                "padding_color_custom": ("STRING", {"default": "#000000", "multiline": False}),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK", "PIPE", "IMAGE")
    RETURN_NAMES = ("cropped_image", "cropped_mask", "pipe", "preview_frame")
    FUNCTION = "crop_to_mask"
    CATEGORY = "Crop And Paste"

    def _make_box(self, bbox, img_w, img_h):
        """Padding + divisible-by centering for one raw bbox. Returns (x1, y1, w, h).
        With aspect set the box may overflow image bounds (filled at extraction)."""
        x_min, x_max, y_min, y_max, raw_w, raw_h = bbox
        if self.padding_mode == "percent":
            bbox_diag = math.sqrt(raw_w**2 + raw_h**2)
            effective_padding = round(bbox_diag * self.padding_percent / 100.0)
        else:
            effective_padding = self.padding_pixels
        # padding_direction: apply the padding on one axis only (both = legacy)
        pad_x = 0 if self.padding_direction == "y_only" else effective_padding
        pad_y = 0 if self.padding_direction == "x_only" else effective_padding

        x1, y1 = max(0, x_min - pad_x), max(0, y_min - pad_y)
        x2, y2 = min(img_w, x_max + pad_x + 1), min(img_h, y_max + pad_y + 1)
        w_base, h_base = x2 - x1, y2 - y1

        bbox_cx = (x_min + x_max) / 2.0
        bbox_cy = (y_min + y_max) / 2.0

        hw = max(self.div_factor, round((w_base / 2.0) / self.div_factor) * self.div_factor)
        hh = max(self.div_factor, round((h_base / 2.0) / self.div_factor) * self.div_factor)

        w = 2 * hw
        h = 2 * hh

        x1 = round(bbox_cx - hw)
        y1 = round(bbox_cy - hh)

        if self.ratio is not None:
            w, h = enforce_aspect(w, h, self.ratio, self.div_factor)
            x1 = round(bbox_cx - w / 2.0)
            y1 = round(bbox_cy - h / 2.0)
            return x1, y1, w, h

        x1 = max(0, min(x1, img_w - w))
        y1 = max(0, min(y1, img_h - h))
        return x1, y1, w, h

    def _chop_box(self, bbox, img_w, img_h):
        """Chop mode: one cut line at the mask edge facing cut_side (extended past the
        edge by the padding), crop box spans from that line to the opposite image edge.
        invert_cut swaps which side of the line becomes the crop. aspect_mode is ignored;
        divisible_by trims at the image-edge side so the mask-side edge stays exact.
        Returns (x1, y1, w, h), always within the image."""
        x_min, x_max, y_min, y_max, raw_w, raw_h = bbox
        if self.padding_mode == "percent":
            bbox_diag = math.sqrt(raw_w**2 + raw_h**2)
            effective_padding = round(bbox_diag * self.padding_percent / 100.0)
        else:
            effective_padding = self.padding_pixels
        pad_x = 0 if self.padding_direction == "y_only" else effective_padding
        pad_y = 0 if self.padding_direction == "x_only" else effective_padding

        # Cut line, extended past the mask edge by padding toward the cut-away side
        if self.cut_side == "down":
            line = min(img_h, y_max + pad_y + 1)
        elif self.cut_side == "up":
            line = max(0, y_min - pad_y)
        elif self.cut_side == "left":
            line = max(0, x_min - pad_x)
        else:  # right
            line = min(img_w, x_max + pad_x + 1)

        div = self.div_factor
        if self.cut_side in ("down", "up"):
            # Full width; keep above/below the line (invert swaps the side)
            keep_above = (self.cut_side == "down") != self.invert_cut
            y1, y2 = (0, line) if keep_above else (line, img_h)
            x1, x2 = 0, img_w
            if x2 - x1 >= 2 * div and (x2 - x1) % div:
                x2 -= (x2 - x1) % div  # trim at image edge, both x sides are image edges
            h = y2 - y1
            if h >= 2 * div and h % div:
                if keep_above:
                    y1 += h % div      # trim at the image-edge side (top)
                else:
                    y2 -= h % div      # trim at the image-edge side (bottom)
            return x1, y1, x2 - x1, y2 - y1
        else:
            keep_left = (self.cut_side == "right") != self.invert_cut
            x1, x2 = (0, line) if keep_left else (line, img_w)
            y1, y2 = 0, img_h
            if y2 - y1 >= 2 * div and (y2 - y1) % div:
                y2 -= (y2 - y1) % div  # trim at image edge, both y sides are image edges
            w = x2 - x1
            if w >= 2 * div and w % div:
                if keep_left:
                    x1 += w % div      # trim at the image-edge side (left)
                else:
                    x2 -= w % div      # trim at the image-edge side (right)
            return x1, y1, x2 - x1, y2 - y1

    def _box(self, bbox, img_w, img_h):
        """Dispatch box builder per crop_mode."""
        if self.crop_mode == "Chop":
            return self._chop_box(bbox, img_w, img_h)
        return self._make_box(bbox, img_w, img_h)

    @staticmethod
    def _parse_padding_color(padding_color, padding_color_custom):
        """Resolve padding_color/padding_color_custom to (r, g, b) floats in 0-1.
        padding_color_custom accepts '#RRGGBB', 'RRGGBB', 3-digit hex, or 'r, g, b' (0-255)."""
        if padding_color == "black":
            return (0.0, 0.0, 0.0)
        if padding_color == "white":
            return (1.0, 1.0, 1.0)
        if padding_color == "gray":
            return (0.5, 0.5, 0.5)
        s = str(padding_color_custom).strip().lstrip("#")
        if "," in s:
            parts = [p.strip() for p in s.split(",")]
            if len(parts) != 3:
                raise ValueError(
                    "CNPCrop padding_color_custom: expected '#RRGGBB' or 'r, g, b' (0-255), got %r" % padding_color_custom
                )
            try:
                vals = [int(p) for p in parts]
            except ValueError:
                raise ValueError(
                    "CNPCrop padding_color_custom RGB values must be integers 0-255, got %r" % padding_color_custom
                )
            if any(v < 0 or v > 255 for v in vals):
                raise ValueError(
                    "CNPCrop padding_color_custom RGB values must be in 0-255, got %r" % padding_color_custom
                )
            return (vals[0] / 255.0, vals[1] / 255.0, vals[2] / 255.0)
        if len(s) == 3:
            s = "".join(c * 2 for c in s)
        if len(s) != 6:
            raise ValueError(
                "CNPCrop padding_color_custom: expected '#RRGGBB' or 'r, g, b' (0-255), got %r" % padding_color_custom
            )
        try:
            rgb = [int(s[i:i + 2], 16) for i in (0, 2, 4)]
        except ValueError:
            raise ValueError(
                "CNPCrop padding_color_custom: invalid hex color %r (expected '#RRGGBB')" % padding_color_custom
            )
        return (rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)

    def crop_to_mask(
        self,
        image,
        mask,
        padding_mode,
        padding_pixels,
        padding_percent,
        resize_enabled,
        longer_side,
        divisible_by,
        batch_box,
        reference_frame,
        aspect_mode,
        aspect_custom,
        padding_direction="both",
        padding_color="black",
        padding_color_custom="#000000",
        crop_mode="Crop",
        cut_side="down",
        invert_cut=False,
    ):
        self.div_factor = int(divisible_by)
        self.padding_mode = padding_mode
        self.padding_pixels = padding_pixels
        self.padding_percent = padding_percent
        self.padding_direction = padding_direction
        self.ratio = parse_aspect_ratio(aspect_mode, aspect_custom)
        self.crop_mode = crop_mode
        self.cut_side = cut_side
        self.invert_cut = bool(invert_cut)
        # Fill color for aspect-overflow area outside the image (mask stays 0 there)
        self.padding_rgb = self._parse_padding_color(padding_color, padding_color_custom)
        div_factor = self.div_factor

        if image.dim() == 3:
            image = image.unsqueeze(0)
        if mask.dim() == 2:
            mask = mask.unsqueeze(0)
        n_images = image.shape[0]
        img_h, img_w = image.shape[1], image.shape[2]

        # Batch broadcast: batch-1 mask/image applies to the whole other batch
        n_masks = mask.shape[0]
        if n_masks == 1 and n_images > 1:
            mask = mask.expand(n_images, *mask.shape[1:])
        elif n_images == 1 and n_masks > 1:
            image = image.expand(n_masks, *image.shape[1:])
            n_images = n_masks
        elif n_images != n_masks:
            raise ValueError(
                f"CNPCrop: image batch ({n_images}) does not match mask batch ({n_masks}); "
                "a batch of 1 is broadcast, otherwise sizes must be equal"
            )

        # Masks created at a different resolution than the image (e.g. auto-masking
        # on a downscaled copy): rescale to image resolution so bboxes and slices
        # are in original image space.
        if mask.shape[1] != img_h or mask.shape[2] != img_w:
            mask = torch.nn.functional.interpolate(
                mask.unsqueeze(1), size=(img_h, img_w), mode="nearest"
            ).squeeze(1)

        bboxes = [find_bbox(mask[b]) for b in range(n_images)]

        # Resolve crop box per frame
        boxes = []
        if batch_box == "per_frame":
            fallback_box = None
            ub = union_bbox(bboxes)
            if ub is not None:
                fallback_box = self._box(ub, img_w, img_h)
            for bb in bboxes:
                if bb[0] is None:
                    # Empty mask: legacy full-image passthrough for single images,
                    # union box of the batch otherwise (keeps batch sizes bounded)
                    boxes.append(fallback_box if (n_images > 1 and fallback_box is not None) else None)
                else:
                    boxes.append(self._box(bb, img_w, img_h))
        elif batch_box == "union":
            ub = union_bbox(bboxes)
            if ub is None:
                boxes = [None] * n_images
            else:
                boxes = [self._box(ub, img_w, img_h)] * n_images
        else:  # reference_fixed / reference_follow
            ref = int(reference_frame)
            if not (0 <= ref < n_images):
                raise ValueError(f"CNPCrop: reference_frame {ref} out of range (batch has {n_images} items)")
            if bboxes[ref][0] is None:
                raise ValueError(f"CNPCrop: mask of reference_frame {ref} is empty")
            fixed_box = self._box(bboxes[ref], img_w, img_h)
            if batch_box == "reference_fixed" or self.crop_mode == "Chop":
                # Chop boxes are anchored to image edges, re-centering has no meaning
                boxes = [fixed_box] * n_images
            else:
                _, _, w, h = fixed_box
                for bb in bboxes:
                    if bb[0] is None:
                        boxes.append(fixed_box)
                        continue
                    cx = (bb[0] + bb[1]) / 2.0
                    cy = (bb[2] + bb[3]) / 2.0
                    x1 = round(cx - w / 2.0)
                    y1 = round(cy - h / 2.0)
                    if self.ratio is None:
                        x1 = max(0, min(x1, img_w - w))
                        y1 = max(0, min(y1, img_h - h))
                    boxes.append((x1, y1, w, h))

        result_images, result_masks, pipe_masks, pipe_data = [], [], [], []

        for b in range(n_images):
            img, msk = image[b], mask[b]
            box = boxes[b]

            if box is None:
                pipe_data.append([0, 0, img_w, img_h, img_w, img_h])
                result_images.append(img)
                result_masks.append(msk)
                pipe_masks.append(msk)
                continue

            x1, y1, w, h = box

            if x1 < 0 or y1 < 0 or x1 + w > img_w or y1 + h > img_h:
                target_img, target_mask = extract_padded(img, msk, x1, y1, w, h, self.padding_rgb)
            else:
                target_img = img[y1 : y1 + h, x1 : x1 + w, :]
                target_mask = msk[y1 : y1 + h, x1 : x1 + w]

            if resize_enabled:
                pil_img = Image.fromarray(
                    (target_img.cpu().numpy() * 255).astype(np.uint8), mode="RGB"
                )
                scale = longer_side / max(w, h)
                nw, nh = (
                    max(div_factor, round((w * scale) / div_factor) * div_factor),
                    max(div_factor, round((h * scale) / div_factor) * div_factor),
                )
                target_img = (
                    torch.tensor(
                        np.array(pil_img.resize((nw, nh), Image.Resampling.LANCZOS)),
                        dtype=torch.float32,
                    )
                    / 255.0
                )
                mask_4d = target_mask.unsqueeze(0).unsqueeze(0)
                target_mask = (
                    torch.nn.functional.interpolate(
                        mask_4d, size=(nh, nw), mode="nearest"
                    )
                    .squeeze(0)
                    .squeeze(0)
                )
            else:
                nw, nh = (
                    max(div_factor, round(w / div_factor) * div_factor),
                    max(div_factor, round(h / div_factor) * div_factor),
                )
                target_img = (
                    torch.nn.functional.interpolate(
                        target_img.permute(2, 0, 1).unsqueeze(0),
                        size=(nh, nw),
                        mode="bilinear",
                    )
                    .squeeze(0)
                    .permute(1, 2, 0)
                )
                mask_4d = target_mask.unsqueeze(0).unsqueeze(0)
                target_mask = (
                    torch.nn.functional.interpolate(
                        mask_4d, size=(nh, nw), mode="nearest"
                    )
                    .squeeze(0)
                    .squeeze(0)
                )

            result_images.append(target_img)
            result_masks.append(target_mask)
            pipe_masks.append(target_mask)
            pipe_data.append([x1, y1, w, h, nw, nh])

        # preview_frame: crop of the selected reference_frame, before uniformization
        # padding; index clamped so the slider doubles as a frame picker in any mode
        preview_idx = min(max(int(reference_frame), 0), n_images - 1)
        preview_frame = result_images[preview_idx].unsqueeze(0)

        # Uniformize batch output: pad smaller crops (image: edge replicate, mask: zeros)
        sizes = {(t.shape[0], t.shape[1]) for t in result_images}
        if len(sizes) > 1:
            oh = max(s[0] for s in sizes)
            ow = max(s[1] for s in sizes)
            padded_imgs, padded_masks = [], []
            for img, msk in zip(result_images, result_masks):
                pi, pm = pad_to_size(img, msk, oh, ow)
                padded_imgs.append(pi)
                padded_masks.append(pm)
            result_images = padded_imgs
            result_masks = padded_masks
            pipe_masks = [m.clone() for m in result_masks]
            for row in pipe_data:
                row.extend([ow - int(row[4]), oh - int(row[5])])  # pad_right, pad_bottom
        else:
            for row in pipe_data:
                row.extend([0, 0])

        pipe = {
            "metadata": torch.tensor(pipe_data, dtype=torch.float32),
            "original_images": image,
            "masks": torch.stack(pipe_masks),
        }
        return (
            torch.stack(result_images, dim=0),
            torch.stack(result_masks, dim=0),
            pipe,
            preview_frame,
        )


class CNPPaste:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "cropped_image": ("IMAGE",),
                "pipe": ("PIPE",),
                "mask_grow": ("INT", {"default": 0, "min": -256, "max": 256, "step": 1}),
                "mask_blur": ("INT", {"default": 0, "min": 0, "max": 256, "step": 1}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "paste_from_pipe"
    CATEGORY = "Crop And Paste"

    # Fixed behavior (no widgets): grow on GPU when available, batch mismatch keeps
    # the first min(cropped, pipe) frames, off-size incoming crops are rescaled back.
    def paste_from_pipe(self, cropped_image, pipe, mask_grow, mask_blur, adjust_device="auto", on_batch_mismatch="use_first", resize_incoming="auto"):
        meta, masks, orig_imgs = (
            pipe["metadata"],
            pipe["masks"],
            pipe["original_images"],
        )
        if cropped_image.dim() == 3:
            cropped_image = cropped_image.unsqueeze(0)

        n_crop = cropped_image.shape[0]
        n_meta = meta.shape[0]
        if n_meta == n_crop:
            indices = range(n_crop)
        elif n_meta == 1:
            indices = [0] * n_crop  # broadcast single pipe entry over whole batch
        elif on_batch_mismatch == "use_first":
            # Video models (H3/Seedance) often emit extra trailing frames; pair the
            # first min(N_crop, N_meta) items and drop the surplus at the end.
            indices = range(min(n_crop, n_meta))
        else:
            raise ValueError(
                f"CNPPaste: cropped_image batch ({n_crop}) does not match pipe batch ({n_meta}). "
                "Use on_batch_mismatch='use_first' to keep the first min(cropped, pipe) frames, "
                "or fix the upstream batch."
            )

        if adjust_device in ("auto", "cuda") and torch.cuda.is_available():
            grow_device = torch.device("cuda")
        else:
            grow_device = None

        result = []
        for b, i in enumerate(indices):
            row = meta[i]
            x, y, w, h, nw, nh = row[:6].int().tolist()
            pad_r, pad_b = row[6:8].int().tolist() if meta.shape[1] >= 8 else (0, 0)

            crop_b = cropped_image[b]
            if crop_b.shape[2] != 3:
                crop_b = crop_b[:, :, :3]
            ih, iw = crop_b.shape[0], crop_b.shape[1]
            exp_h, exp_w = nh + pad_b, nw + pad_r
            # Intermediate nodes (nano-Banana "2K", upscalers) may change the crop
            # size: scale back to the expected padded crop size before trimming.
            if resize_incoming != "off" and (ih, iw) != (exp_h, exp_w) and nh > 0 and nw > 0:
                pil_in = Image.fromarray(
                    (crop_b.cpu().numpy() * 255).astype(np.uint8), mode="RGB"
                )
                crop_b = (
                    torch.tensor(
                        np.array(pil_in.resize((exp_w, exp_h), Image.Resampling.LANCZOS)),
                        dtype=torch.float32,
                    )
                    / 255.0
                )
                ih, iw = exp_h, exp_w
            # Trim uniformization padding (metadata stores the true crop size)
            if nh > 0 and nw > 0 and ih >= nh and iw >= nw:
                crop_b = crop_b[:nh, :nw, :]

            # Resize to match original crop box (padded size)
            pil_img = Image.fromarray(
                (crop_b.cpu().numpy() * 255).astype(np.uint8), mode="RGB"
            )
            crop_img_resized = (
                torch.tensor(
                    np.array(pil_img.resize((w, h), Image.Resampling.LANCZOS)),
                    dtype=torch.float32,
                )
                / 255.0
            )

            mask_i = masks[i]
            if nh > 0 and nw > 0 and mask_i.shape[0] >= nh and mask_i.shape[1] >= nw:
                mask_i = mask_i[:nh, :nw]

            mask_resized = (
                torch.nn.functional.interpolate(
                    mask_i.unsqueeze(0).unsqueeze(0), size=(h, w), mode="nearest"
                )
                .squeeze(0)
                .squeeze(0)
            )

            canvas = orig_imgs[min(i, orig_imgs.shape[0] - 1)].clone()
            crop_img_resized = crop_img_resized.to(canvas.device)

            # Use actual resulting shapes
            actual_h, actual_w = crop_img_resized.shape[0], crop_img_resized.shape[1]
            mask_resized_final = (
                torch.nn.functional.interpolate(
                    mask_resized.unsqueeze(0).unsqueeze(0),
                    size=(actual_h, actual_w),
                    mode="nearest",
                )
                .squeeze(0)
                .squeeze(0)
            )
            mask_resized_final = adjust_mask(mask_resized_final, mask_grow, mask_blur, grow_device)

            # Clip paste box to canvas bounds (crop box may overflow the image)
            ch, cw = canvas.shape[0], canvas.shape[1]
            dx1, dy1 = max(0, x), max(0, y)
            dx2, dy2 = min(cw, x + actual_w), min(ch, y + actual_h)
            if dx2 > dx1 and dy2 > dy1:
                sx1, sy1 = dx1 - x, dy1 - y
                sw, sh = dx2 - dx1, dy2 - dy1
                m_exp = (
                    mask_resized_final[sy1 : sy1 + sh, sx1 : sx1 + sw]
                    .unsqueeze(-1)
                    .expand(-1, -1, 3)
                )
                canvas[dy1:dy2, dx1:dx2, :3] = (
                    crop_img_resized[sy1 : sy1 + sh, sx1 : sx1 + sw] * m_exp
                ) + (canvas[dy1:dy2, dx1:dx2, :3] * (1.0 - m_exp))
            result.append(canvas)

        return (torch.stack(result, dim=0),)


NODE_CLASS_MAPPINGS = {"CNPCrop": CNPCrop, "CNPPaste": CNPPaste}
NODE_DISPLAY_NAME_MAPPINGS = {"CNPCrop": "CNP Crop", "CNPPaste": "CNP Paste"}
