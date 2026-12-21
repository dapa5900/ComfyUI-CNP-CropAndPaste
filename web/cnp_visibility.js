// CNP Crop: show only the widgets relevant to the current settings.
// Purely cosmetic - hidden widgets keep their values and are serialized
// normally; if this extension does not load, every widget stays visible.
import { app } from "../../../scripts/app.js";

const HIDE = (w, hide) => {
  if (!w) return;
  w.options = w.options || {};
  if (w.options.hide !== hide) {
    w.options.hide = hide;
  }
};

app.registerExtension({
  name: "CNP.CropVisibility",

  nodeCreated(node) {
    if (node.comfyClass !== "CNPCrop") return;

    const get = (name) => node.widgets?.find((w) => w.name === name);
    const val = (name) => get(name)?.value;

    const update = () => {
      const chop = val("mode") === "Chop";
      const crop = !chop;
      const aspect = val("aspect") ?? "none";
      const resize = !!val("resize");
      const resizeMode = val("resize_mode") ?? "longer_side";
      const padUnit = val("padding_unit") ?? "pixels";
      const padColor = val("padding_color") ?? "black";

      HIDE(get("chop_direction"), !chop);
      HIDE(get("chop_invert"), !chop);
      HIDE(get("chop_fill"), !chop);

      HIDE(get("aspect"), !crop);
      HIDE(get("aspect_custom"), !(crop && aspect === "custom"));

      HIDE(get("padding_pixels"), padUnit !== "pixels");
      HIDE(get("padding_percent"), padUnit !== "percent");

      HIDE(get("resize_mode"), !resize);
      HIDE(get("resize_longer_side"), !(resize && resizeMode === "longer_side"));
      HIDE(get("resize_megapixels"), !(resize && resizeMode === "megapixels"));
      HIDE(get("resize_divisible_by"), !resize);

      // padding color matters for aspect overflow (Crop) and chopped-area fill (Chop)
      const colorUsed = (crop && aspect !== "none") || (chop && !!val("chop_fill"));
      HIDE(get("padding_color"), !colorUsed);
      HIDE(get("padding_color_custom"), !(colorUsed && padColor === "custom"));

      node.setDirtyCanvas(true, false);
    };

    // re-evaluate on every widget change (keep any existing handler)
    const prev = node.onWidgetChanged;
    node.onWidgetChanged = (...args) => {
      update();
      if (prev) return prev.apply(node, args);
    };

    // initial pass (deferred so all widgets exist)
    setTimeout(update, 0);
  },
});
