// CNP Crop: show only the widgets relevant to the current settings.
// Purely cosmetic - hidden widgets keep their values and are serialized
// normally; if this extension does not load, every widget stays visible.
import { app } from "../../../scripts/app.js";

console.log("[CNP] visibility ext geladen");

const HIDE = (w, hide) => {
  if (!w) return;
  w.options = w.options || {};
  if (w.options.hide !== hide) {
    w.options.hide = hide;
  }
};

const cnpHook = (node) => {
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

    // force a full redraw AND re-layout so hidden widgets vanish immediately
    node.setDirtyCanvas(true, true);
    try {
      node.setSize(node.computeSize());
    } catch (e) { /* size helpers differ between frontends - redraw is enough */ }
    node.graphcanvas?.setDirty?.(true);
    node.setDirtyCanvas(true, true);
  };

  // wrap every widget's own callback: fires on any user edit regardless of
  // how the frontend dispatches node-level change events
  (node.widgets || []).forEach((w) => {
    if (!w.callback || w._cnpWrapped) return;
    const orig = w.callback;
    w._cnpWrapped = true;
    w.callback = function (...args) {
      const r = orig.apply(this, args);
      update();
      return r;
    };
  });

  node.cnpUpdate = update;
  update();
};

app.registerExtension({
  name: "CNP.CropVisibility",

  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "CNPCrop") return;

    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
      cnpHook(this); // widgets exist after the original ran
      return r;
    };

    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function (info) {
      const r = onConfigure ? onConfigure.apply(this, arguments) : undefined;
      // after workflow load: widget values are restored - re-apply the rules
      if (this.cnpUpdate) this.cnpUpdate();
      else if (this.widgets) cnpHook(this);
      return r;
    };

    const onAdded = nodeType.prototype.onAdded;
    nodeType.prototype.onAdded = function () {
      const r = onAdded ? onAdded.apply(this, arguments) : undefined;
      if (this.cnpUpdate) this.cnpUpdate();
      return r;
    };
  },
});
