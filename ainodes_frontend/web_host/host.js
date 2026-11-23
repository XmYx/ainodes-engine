/* Per-node widget host.
 *
 * Reproduces just enough of ComfyUI's node lifecycle for a pack's JavaScript
 * extension to attach its widgets to one node, then renders those widgets as
 * ordinary DOM and mirrors their values back to aiNodes.
 *
 * The lifecycle below is the order ComfyUI's app.js uses:
 *   init -> addCustomNodeDefs -> getCustomWidgets -> beforeRegisterNodeDef
 *   -> construct the node (onNodeCreated) -> nodeCreated -> setup
 * Extensions that patch nodeType.prototype in beforeRegisterNodeDef and then
 * expect their override to run on construction therefore behave normally.
 */
import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";
import * as widgetsModule from "/scripts/widgets.js";
import * as uiModule from "/scripts/ui.js";
import * as utilsModule from "/scripts/utils.js";
import * as domWidgetModule from "/scripts/domWidget.js";
import * as widgetInputsModule from "/scripts/widgetInputs.js";
import * as litegraphModule from "/scripts/litegraph.js";
import * as changeTrackerModule from "/scripts/changeTracker.js";
import * as pnginfoModule from "/scripts/pnginfo.js";
import * as loggingModule from "/scripts/logging.js";

const { ComfyWidgets } = widgetsModule;

// In ComfyUI `app.widgets` is the merged widget registry that
// getCustomWidgets() extends; VideoHelperSuite calls app.widgets.VHSPATH().
app.widgets = ComfyWidgets;

/* The packaged ComfyUI frontend also publishes every module on
 * window.comfyAPI, and a lot of packs read it from there instead of
 * importing - `window.comfyAPI.app.app`, `window.comfyAPI.widgetInputs.*`.
 * Missing it is what produced "Cannot read properties of undefined". */
window.comfyAPI = Object.assign(window.comfyAPI || {}, {
  app: { app, ComfyApp: app.constructor, ANIM_PREVIEW_WIDGET: "$$ainodes-anim-preview" },
  api: { api, ComfyApi: api.constructor },
  widgets: widgetsModule,
  ui: uiModule,
  utils: utilsModule,
  domWidget: domWidgetModule,
  widgetInputs: widgetInputsModule,
  litegraph: litegraphModule,
  changeTracker: changeTrackerModule,
  pnginfo: pnginfoModule,
  logging: loggingModule,
  // a few packs look these up by their build-time names
  dialog: { ComfyDialog: uiModule.ComfyDialog },
  button: {}, buttonGroup: {}, menu: {}, settingStore: {}, toastStore: {},
});

const params = new URLSearchParams(location.search);
const NODE_KEY = params.get("node") || "";
const INSTANCE = params.get("instance") || "0";
const IMPORT_ALL = params.get("all") === "1";
const SHOW_DECLARED = params.get("declared") === "1";

const statusEl = () => document.getElementById("status");
const widgetsEl = () => document.getElementById("widgets");
const notesEl = () => document.getElementById("notes");

const state = {
  node: null,
  values: {},
  declaredChanges: {},
  baseline: {},
  loadedFiles: [],
  failedFiles: [],
  extensions: [],
};

/* ------------------------------------------------------------- reporting */

function log(message) {
  const line = document.createElement("div");
  line.className = "note";
  line.textContent = message;
  notesEl()?.append(line);
  // also visible in the Qt console
  console.log("[ainodes]", message);
}

function setStatus(text, kind = "") {
  const el = statusEl();
  if (!el) return;
  el.textContent = text;
  el.className = kind;
}

/* --------------------------------------------------------- value plumbing */

let postTimer = null;
function pushValues() {
  clearTimeout(postTimer);
  postTimer = setTimeout(() => {
    fetch(`/ainodes/widgets/${encodeURIComponent(INSTANCE)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        node: NODE_KEY,
        values: { ...state.values, ...state.declaredChanges },
        declared: Object.keys(state.declaredChanges),
      }),
    }).catch((error) => console.warn("[ainodes] value push failed", error));
  }, 30);
}

function setValue(name, value) {
  const widget = state.node?.findWidgetByName?.(name);
  if (widget && widget._declared && !SHOW_DECLARED) return;
  state.values[name] = value;
  pushValues();
}

/* Many packs write a widget by assigning `widget.value = ...` directly - the
 * spline and points editors store their whole curve that way - which fires
 * no callback. So every widget is compared against what was last reported,
 * a few times a second, and changes are pushed. */

function widgetSnapshot(widget) {
  let value = widget.value;
  try {
    if (widget.getValue) value = widget.getValue();
  } catch (error) { void error; }
  return value;
}

function serialised(value) {
  try { return JSON.stringify(value); } catch { return String(value); }
}

function takeBaseline() {
  for (const widget of state.node?.widgets || []) {
    state.baseline[widget.name] = serialised(widgetSnapshot(widget));
  }
}

function poll() {
  let changed = false;
  for (const widget of state.node?.widgets || []) {
    const value = widgetSnapshot(widget);
    const text = serialised(value);
    if (state.baseline[widget.name] === text) continue;
    state.baseline[widget.name] = text;
    const clean = safeJson(value);
    if (widget._declared) {
      state.declaredChanges[widget.name] = clean;
    } else {
      state.values[widget.name] = clean;
    }
    changed = true;
  }
  if (changed) pushValues();
}

/* ------------------------------------------------- the litegraph node stub */

function makeWidget(node, type, name, value, callback, options = {}) {
  const widget = {
    type: String(type || "text").toLowerCase(),
    name,
    value,
    options: options || {},
    callback,
    y: 0,
    computeSize() { return [200, 20]; },
    onRemove() {},
  };
  node.widgets.push(widget);
  return widget;
}

function makeNode(nodeType, nodeData) {
  const node = Object.create(nodeType.prototype);

  node.widgets = [];
  node.inputs = [];
  node.outputs = [];
  node.properties = {};
  node.title = nodeData.display_name || nodeData.name;
  node.comfyClass = nodeData.name;
  node.type = nodeData.name;
  node.id = Number(INSTANCE) || 1;
  node.size = [360, 200];
  node.flags = {};
  node.graph = app.graph;
  node.mode = 0;
  node.serialize_widgets = true;
  node.widgets_values = [];

  node.addWidget = (type, name, value, callback, options) =>
    makeWidget(node, type, name, value, callback, options);
  node.addCustomWidget = (widget) => { node.widgets.push(widget); return widget; };
  node.addDOMWidget = (name, type, element, options = {}) => {
    const widget = makeWidget(node, type || "dom", name, options.getValue?.() ?? "",
                              options.callback, options);
    widget.element = element;
    widget.getValue = options.getValue;
    widget.setValue = options.setValue;
    return widget;
  };
  node.findWidgetByName = (name) => node.widgets.find((w) => w.name === name);
  node.addInput = (name, type, extra) => {
    const input = { name, type, link: null, ...(extra || {}) };
    node.inputs.push(input);
    return input;
  };
  node.addOutput = (name, type, extra) => {
    const output = { name, type, links: null, ...(extra || {}) };
    node.outputs.push(output);
    return output;
  };
  node.removeInput = (index) => node.inputs.splice(index, 1);
  node.removeOutput = (index) => node.outputs.splice(index, 1);
  node.getInputData = () => undefined;
  node.getInputNode = () => null;
  node.getInputLink = () => null;
  node.setOutputData = () => {};
  node.setProperty = (key, value) => { node.properties[key] = value; };
  node.setSize = (size) => { node.size = size; };
  node.setDirtyCanvas = () => {};
  node.onResize = node.onResize || (() => {});
  node.getExtraMenuOptions = node.getExtraMenuOptions || (() => []);
  node.applyToGraph = node.applyToGraph || (() => {});
  node.serialize = () => ({ widgets_values: node.widgets.map((w) => w.value) });
  node.computeSize = () => node.size;

  return node;
}

function makeRegisteredNode(Klass, NodeType, nodeData) {
  let node = null;
  try {
    node = new Klass(nodeData.display_name || NODE_KEY);
  } catch (error) {
    log(`constructing the registered ${NODE_KEY} class failed: ${error}`);
    return makeNode(NodeType, nodeData);
  }
  // Give the instance the same helpers makeNode provides, without replacing
  // methods the class defines itself.
  const scaffold = makeNode(NodeType, nodeData);
  for (const [key, value] of Object.entries(scaffold)) {
    if (node[key] === undefined) node[key] = value;
  }
  node.widgets = node.widgets || [];
  node.comfyClass = NODE_KEY;
  node.type = NODE_KEY;
  if (typeof node.addWidget !== "function") node.addWidget = scaffold.addWidget;
  if (typeof node.findWidgetByName !== "function") {
    node.findWidgetByName = (name) => node.widgets.find((w) => w.name === name);
  }
  return node;
}

/* ---------------------------------------------- declared (Python) inputs */

const WIDGET_TYPES = new Set(["INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"]);

function buildDeclared(node, nodeData) {
  const sections = [nodeData.input?.required || {}, nodeData.input?.optional || {}];
  for (const section of sections) {
    for (const [name, spec] of Object.entries(section)) {
      const head = Array.isArray(spec) ? spec[0] : spec;
      const options = (Array.isArray(spec) && spec[1]) || {};
      let widget = null;
      try {
        if (Array.isArray(head)) {
          widget = ComfyWidgets.COMBO(node, name, [head, options], app)?.widget;
        } else if (WIDGET_TYPES.has(head) && !options.forceInput) {
          const builder = head === "COMBO" ? ComfyWidgets.COMBO : ComfyWidgets[head];
          const args = head === "COMBO" ? [options.options || [], options] : spec;
          widget = builder(node, name, args, app)?.widget;
        } else if (ComfyWidgets[head]) {
          // a type a pack registered through getCustomWidgets()
          widget = ComfyWidgets[head](node, name, spec, app)?.widget;
        } else {
          node.addInput(name, head);
        }
      } catch (error) {
        log(`declared widget ${name}: ${error}`);
      }
      if (widget) widget._declared = true;
    }
  }
  const outputs = nodeData.output || [];
  const names = nodeData.output_name || [];
  outputs.forEach((type, index) => node.addOutput(names[index] || type, type));
}

/* ------------------------------------------------------------- rendering */

function labelFor(widget) {
  if (widget._noLabel) return "";
  return widget.options?.label || widget.name || widget.type;
}

function renderRow(widget, control) {
  const row = document.createElement("div");
  row.className = "row";
  const label = document.createElement("label");
  label.textContent = labelFor(widget);
  label.title = `${widget.type}${widget.options?.tooltip ? " - " + widget.options.tooltip : ""}`;
  row.append(label, control);
  widgetsEl().append(row);
  return row;
}

async function uploadFile(file) {
  const body = new FormData();
  body.append("image", file, file.name);
  body.append("overwrite", "true");
  const response = await api.fetchApi("/upload/image", { method: "POST", body });
  if (!response.ok) throw new Error(`upload failed: ${response.status}`);
  const data = await response.json();
  return data.subfolder ? `${data.subfolder}/${data.name}` : data.name;
}

const STANDARD_TYPES = new Set(["number", "slider", "combo", "toggle", "boolean",
  "text", "string", "customtext", "button", "ainodes-upload", "imageupload"]);

/* A widget that paints itself (litegraph's draw/mouse protocol) gets its own
 * canvas, redrawn after every interaction - which is all litegraph does for
 * it on the shared canvas in ComfyUI. */
function renderDrawnWidget(widget) {
  const canvas = document.createElement("canvas");
  canvas.className = "drawn-widget";
  const width = Math.max(200, widgetsEl().clientWidth || 360);
  let height = 26;
  try {
    const size = widget.computeSize?.(width);
    if (size && size[1]) height = Math.max(20, Math.min(600, size[1]));
  } catch (error) { void error; }
  const ratio = window.devicePixelRatio || 1;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  canvas.style.height = `${height}px`;

  const ctx = canvas.getContext("2d");
  const draw = () => {
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    try {
      widget.draw(ctx, state.node, width, 0, height);
    } catch (error) {
      ctx.fillStyle = "#ff6b6b";
      ctx.fillText(String(error).slice(0, 60), 4, 14);
    }
  };

  const forward = (type) => (event) => {
    if (typeof widget.mouse !== "function") return;
    const rect = canvas.getBoundingClientRect();
    const pos = [event.clientX - rect.left, event.clientY - rect.top];
    const synthetic = Object.assign(Object.create(event), {
      type, canvasX: pos[0], canvasY: pos[1],
    });
    try {
      widget.mouse(synthetic, pos, state.node);
    } catch (error) {
      log(`${widget.name}.mouse: ${error}`);
    }
    draw();
    setValue(widget.name, safeJson(widget.value));
  };
  canvas.addEventListener("pointerdown", (e) => {
    canvas.setPointerCapture(e.pointerId);
    forward("pointerdown")(e);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (e.buttons) forward("pointermove")(e);
  });
  canvas.addEventListener("pointerup", forward("pointerup"));

  const row = document.createElement("div");
  row.className = "row stacked";
  row.append(canvas);
  widgetsEl().append(row);
  draw();
  setValue(widget.name, safeJson(widget.value));
}

function renderWidget(widget) {
  const type = (widget.type || "").toLowerCase();

  if (!widget.element && typeof widget.draw === "function" && !STANDARD_TYPES.has(type)) {
    renderDrawnWidget(widget);
    return;
  }

  // A DOM widget brings its own element - this is the whole point of the
  // panel: canvases, croppers and preview widgets appear as themselves.
  if (widget.element) {
    const holder = document.createElement("div");
    holder.className = "dom-widget";
    holder.append(widget.element);
    const row = document.createElement("div");
    row.className = "row stacked";
    const label = document.createElement("label");
    label.textContent = labelFor(widget);
    row.append(label, holder);
    widgetsEl().append(row);
    if (widget.getValue) setValue(widget.name, safeJson(widget.getValue()));
    return;
  }

  if (type === "button") {
    const button = document.createElement("button");
    button.textContent = labelFor(widget);
    button.onclick = () => {
      try { widget.callback?.(widget.value); } catch (e) { log(`${widget.name}: ${e}`); }
    };
    renderRow({ ...widget, _noLabel: true }, button);
    return;
  }

  if (type === "toggle" || type === "boolean") {
    const input = document.createElement("input");
    input.type = "checkbox";
    input.checked = Boolean(widget.value);
    input.onchange = () => commit(widget, input.checked);
    renderRow(widget, input);
    setValue(widget.name, Boolean(widget.value));
    return;
  }

  if (type === "combo") {
    const select = document.createElement("select");
    const values = widget.options?.values;
    const list = typeof values === "function" ? values(widget, state.node) : (values || []);
    for (const value of list) {
      const option = document.createElement("option");
      option.value = String(value);
      option.textContent = String(value);
      select.append(option);
    }
    if (widget.value != null) select.value = String(widget.value);
    select.onchange = () => commit(widget, select.value);
    renderRow(widget, select);
    setValue(widget.name, select.value);
    return;
  }

  if (type === "number" || type === "slider") {
    const input = document.createElement("input");
    input.type = type === "slider" ? "range" : "number";
    const options = widget.options || {};
    if (options.min != null) input.min = options.min;
    if (options.max != null) input.max = options.max;
    input.step = options.step ?? (options.precision === 0 ? 1 : 0.01);
    input.value = widget.value ?? 0;
    input.oninput = () => commit(widget, Number(input.value));
    renderRow(widget, input);
    setValue(widget.name, Number(widget.value ?? 0));
    return;
  }

  if (type === "ainodes-upload" || type === "imageupload") {
    const wrap = document.createElement("div");
    wrap.className = "upload";
    const input = document.createElement("input");
    input.type = "file";
    input.accept = widget.options?.accept || "image/*";
    const shown = document.createElement("span");
    shown.textContent = widget.value || "none";
    input.onchange = async () => {
      const file = input.files?.[0];
      if (!file) return;
      shown.textContent = "uploading...";
      try {
        const name = await uploadFile(file);
        shown.textContent = name;
        commit(widget, name);
      } catch (error) {
        shown.textContent = String(error);
      }
    };
    wrap.append(input, shown);
    renderRow(widget, wrap);
    return;
  }

  // text, customtext, string, and anything unrecognised
  const multiline = type === "customtext" || widget.options?.multiline;
  const input = document.createElement(multiline ? "textarea" : "input");
  if (!multiline) input.type = "text";
  input.value = widget.value ?? "";
  if (widget.options?.placeholder) input.placeholder = widget.options.placeholder;
  input.oninput = () => commit(widget, input.value);
  renderRow(widget, input);
  setValue(widget.name, widget.value ?? "");
}

function commit(widget, value) {
  widget.value = value;
  try { widget.callback?.(value, null, state.node); } catch (e) { log(`${widget.name}: ${e}`); }
  try { widget.setValue?.(value); } catch (e) { void e; }
  setValue(widget.name, value);
}

function safeJson(value) {
  if (value == null) return value;
  if (typeof value === "object") {
    try { return JSON.parse(JSON.stringify(value)); } catch { return String(value); }
  }
  return value;
}

/* ------------------------------------------------------------ the sequence */

async function loadExtensions() {
  const response = await fetch(
    `/ainodes/extensions.json?node=${encodeURIComponent(NODE_KEY)}`);
  const info = await response.json();
  const packs = IMPORT_ALL ? info.packs : info.packs.filter((pack) => pack.owner);

  if (!packs.length) {
    log(info.owner
      ? `pack "${info.owner}" has no .js files`
      : `no web extension traced to ${NODE_KEY}; add ?all=1 to load every pack`);
  }

  for (const pack of packs) {
    for (const file of pack.files) {
      try {
        await import(file);
        state.loadedFiles.push(file);
      } catch (error) {
        state.failedFiles.push([file, String(error)]);
        log(`could not load ${file}: ${error}`);
      }
    }
  }
  state.extensions = app.extensions.slice();
}

async function nodeDefinition() {
  const response = await api.fetchApi(
    `/object_info/${encodeURIComponent(NODE_KEY)}`);
  if (!response.ok) throw new Error(`/object_info said ${response.status}`);
  const data = await response.json();
  const def = data[NODE_KEY] || Object.values(data)[0];
  if (!def) throw new Error(`${NODE_KEY} is not in /object_info`);
  return def;
}

async function run(extension, hook, ...args) {
  const fn = extension?.[hook];
  if (typeof fn !== "function") return;
  try {
    await fn.call(extension, ...args);
  } catch (error) {
    log(`${extension.name}.${hook}: ${error}`);
  }
}

async function main() {
  window.ainodes = {
    log,
    values: () => state.values,
    setValues(incoming) {
      for (const [name, value] of Object.entries(incoming || {})) {
        const widget = state.node?.findWidgetByName(name);
        if (!widget) continue;
        widget.value = value;
        try { widget.setValue?.(value); } catch (error) { void error; }
        state.baseline[name] = serialised(value);
        if (!widget._declared) state.values[name] = value;
      }
      render();
    },
    report: () => ({
      node: NODE_KEY,
      widgets: (state.node?.widgets || [])
        .filter((w) => !w._declared)
        .map((w) => ({ name: w.name, type: w.type, dom: Boolean(w.element) })),
      declared: (state.node?.widgets || []).filter((w) => w._declared).length,
      notes: Array.from(document.querySelectorAll("#notes .note")).map((n) => n.textContent),
      loaded: state.loadedFiles,
      failed: state.failedFiles,
      extensions: state.extensions.map((e) => e.name),
    }),
  };

  applyTheme();

  if (!NODE_KEY) {
    setStatus("no ?node= given", "bad");
    return;
  }

  setStatus("loading extensions...");
  await loadExtensions();

  setStatus("reading the node definition...");
  const nodeData = await nodeDefinition();

  for (const extension of state.extensions) await run(extension, "init", app);
  for (const extension of state.extensions) {
    await run(extension, "addCustomNodeDefs", { [NODE_KEY]: nodeData }, app);
    let custom = null;
    try {
      custom = await extension.getCustomWidgets?.(app);
    } catch (error) {
      log(`${extension.name}.getCustomWidgets: ${error}`);
    }
    if (custom) Object.assign(ComfyWidgets, custom);
  }

  class NodeType {}
  NodeType.comfyClass = NODE_KEY;
  NodeType.nodeData = nodeData;
  NodeType.title = nodeData.display_name || NODE_KEY;
  NodeType.prototype.comfyClass = NODE_KEY;

  for (const extension of state.extensions) {
    await run(extension, "beforeRegisterNodeDef", NodeType, nodeData, app);
  }

  // rgthree and others register a whole replacement class for the node type
  // and add their widgets in its constructor; use it when there is one.
  const registered = window.LiteGraph?.getNodeType?.(NODE_KEY);
  const node = registered ? makeRegisteredNode(registered, NodeType, nodeData)
                          : makeNode(NodeType, nodeData);
  state.node = node;
  app.graph.add(node);

  // ComfyUI builds a node's declared widgets, sockets and outputs *before*
  // onNodeCreated runs, and a lot of extensions look those widgets up by name
  // to hang behaviour off them. Skipping this made them bail out quietly.
  buildDeclared(node, nodeData);

  try {
    node.onNodeCreated?.();
  } catch (error) {
    log(`onNodeCreated: ${error}`);
  }

  for (const extension of state.extensions) await run(extension, "nodeCreated", node, app);
  for (const extension of state.extensions) await run(extension, "setup", app);

  // ComfyUI restores a saved node after construction: widgets_values first,
  // then onConfigure - which is where extensions reload their own state.
  await restoreInitialValues(node);

  render();
  takeBaseline();
  setInterval(poll, 400);
}

async function restoreInitialValues(node) {
  let initial = {};
  try {
    const response = await fetch(
      `/ainodes/widgets/${encodeURIComponent(INSTANCE)}/initial`);
    if (response.ok) initial = await response.json();
  } catch (error) { void error; }
  if (!initial || !Object.keys(initial).length) return;
  for (const [name, value] of Object.entries(initial)) {
    const widget = node.findWidgetByName(name);
    if (!widget) continue;
    try {
      widget.value = value;
      widget.setValue?.(value);
      widget.callback?.(value, null, node);
    } catch (error) {
      log(`restoring ${name}: ${error}`);
    }
  }
  try {
    node.onConfigure?.({ widgets_values: node.widgets.map((w) => w.value) });
  } catch (error) {
    log(`onConfigure: ${error}`);
  }
}

function render() {
  const container = widgetsEl();
  container.textContent = "";
  const widgets = (state.node?.widgets || [])
    .filter((widget) => SHOW_DECLARED || !widget._declared);
  for (const widget of widgets) {
    try {
      renderWidget(widget);
    } catch (error) {
      log(`could not render ${widget.name}: ${error}`);
    }
  }
  const extensionCount = state.extensions.length;
  if (!widgets.length) {
    setStatus(extensionCount
      ? `${extensionCount} extension(s) loaded; this node gets no widgets from JS`
      : "no JavaScript widgets", "dim");
  } else {
    setStatus(`${widgets.length} JS widget(s) from ${extensionCount} extension(s)`, "ok");
  }
  pushValues();
}

function applyTheme() {
  const palette = params.get("palette");
  if (!palette) return;
  try {
    const colors = JSON.parse(palette);
    const root = document.documentElement;
    for (const [key, value] of Object.entries(colors)) {
      root.style.setProperty(`--${key}`, value);
    }
  } catch (error) {
    console.warn("[ainodes] bad palette", error);
  }
}

main().catch((error) => {
  setStatus(String(error), "bad");
  log(String(error?.stack || error));
});
