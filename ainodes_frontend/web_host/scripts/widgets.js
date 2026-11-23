/* Stand-in for ComfyUI's scripts/widgets.js.
 *
 * ComfyWidgets.X(node, name, inputData, app) is how a pack adds a typed
 * widget from JS. Each one here creates the same widget object litegraph
 * would, and leaves the rendering to host.js.
 */
import { app } from "./app.js";

function base(node, name, type, value, options = {}) {
  const widget = node.addWidget(type, name, value, (v) => { widget.value = v; }, options);
  return { widget };
}

export const ComfyWidgets = {
  INT(node, name, inputData) {
    const options = (inputData && inputData[1]) || {};
    return base(node, name, "number", options.default ?? 0,
      { min: options.min ?? -2147483648, max: options.max ?? 2147483647,
        step: options.step ?? 1, precision: 0, ...options });
  },
  FLOAT(node, name, inputData) {
    const options = (inputData && inputData[1]) || {};
    return base(node, name, "number", options.default ?? 0,
      { min: options.min ?? -1e9, max: options.max ?? 1e9,
        step: options.step ?? 0.01, precision: options.precision ?? 2, ...options });
  },
  BOOLEAN(node, name, inputData) {
    const options = (inputData && inputData[1]) || {};
    return base(node, name, "toggle", options.default ?? false, options);
  },
  STRING(node, name, inputData) {
    const options = (inputData && inputData[1]) || {};
    if (!options.multiline) {
      return base(node, name, "text", options.default ?? "", options);
    }
    // ComfyUI's multiline string is a DOM widget whose textarea is exposed as
    // `inputEl`; packs reach into it (rgthree sets inputEl.readOnly).
    const textarea = document.createElement("textarea");
    textarea.value = options.default ?? "";
    if (options.placeholder) textarea.placeholder = options.placeholder;
    const widget = node.addDOMWidget(name, "customtext", textarea, {
      getValue: () => textarea.value,
      setValue: (v) => { textarea.value = v ?? ""; },
    });
    widget.inputEl = textarea;
    Object.defineProperty(widget, "value", {
      get: () => textarea.value,
      set: (v) => { textarea.value = v ?? ""; },
      configurable: true,
    });
    return { widget };
  },
  COMBO(node, name, inputData) {
    const values = (inputData && inputData[0]) || [];
    const options = (inputData && inputData[1]) || {};
    return base(node, name, "combo", options.default ?? values[0],
      { values, ...options });
  },
  IMAGEUPLOAD(node, name, inputData) {
    const options = (inputData && inputData[1]) || {};
    return base(node, name, "ainodes-upload", options.default ?? "",
      { accept: options.accept || "image/*", ...options });
  },
};

export function addValueControlWidget(node, targetWidget, defaultValue = "randomize",
                                      values, widgetName = "control_after_generate") {
  return node.addWidget("combo", widgetName, defaultValue, () => {},
    { values: values || ["fixed", "increment", "decrement", "randomize"],
      serialize: false, _target: targetWidget?.name });
}

export function addValueControlWidgets(node, targetWidget, defaultValue, options) {
  void options;
  return [addValueControlWidget(node, targetWidget, defaultValue)];
}

export function initWidgets() {}
export { app };
