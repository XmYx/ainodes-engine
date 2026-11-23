/* The litegraph surface ComfyUI's frontend puts on `window`.
 *
 * Packs reach for the globals `LiteGraph`, `LGraphNode` and `LGraphCanvas`
 * directly - usually at module top level, to subclass a node or patch a
 * canvas method - so they have to exist before any extension is imported, or
 * the module throws "LiteGraph is not defined" while linking.
 */

export class LGraphNode {
  constructor(title) {
    this.title = title || "Node";
    this.widgets = [];
    this.inputs = [];
    this.outputs = [];
    this.properties = {};
    this.size = [240, 100];
    this.flags = {};
    this.mode = 0;
  }
  addWidget(type, name, value, callback, options) {
    const widget = { type, name, value, callback, options: options || {} };
    this.widgets.push(widget);
    return widget;
  }
  addCustomWidget(widget) { this.widgets.push(widget); return widget; }
  addInput(name, type, extra) {
    const input = { name, type, link: null, ...(extra || {}) };
    this.inputs.push(input); return input;
  }
  addOutput(name, type, extra) {
    const output = { name, type, links: null, ...(extra || {}) };
    this.outputs.push(output); return output;
  }
  removeInput(i) { this.inputs.splice(i, 1); }
  removeOutput(i) { this.outputs.splice(i, 1); }
  findWidgetByName(name) { return this.widgets.find((w) => w.name === name); }
  getInputData() {}
  setOutputData() {}
  setProperty(k, v) { this.properties[k] = v; }
  setSize(size) { this.size = size; }
  setDirtyCanvas() {}
  computeSize() { return this.size; }
  serialize() { return { widgets_values: this.widgets.map((w) => w.value) }; }
  onRemoved() {}
}

export class LGraphGroup {
  constructor() { this.title = "Group"; this._bounding = [0, 0, 140, 80]; }
  recomputeInsideNodes() {}
}

export class LGraphCanvas {
  constructor() { this.selected_nodes = {}; this.graph = null; }
  static onMenuNodeMode() {}
  static onMenuNodeColors() {}
  static onShowPropertyEditor() {}
  static getPropertyPrintableValue(value) { return String(value); }
  setDirty() {}
  draw() {}
  drawNodeShape() {}
  drawNodeWidgets() {}
  computeVisibleNodes() { return []; }
}

export class LGraph {
  constructor() { this._nodes = []; this._groups = []; }
  add(node) { this._nodes.push(node); return node; }
  remove() {}
  getNodeById() { return null; }
  setDirtyCanvas() {}
  change() {}
  serialize() { return { nodes: [], links: [] }; }
}

const registered = {};

export const LiteGraph = {
  LGraphNode,
  LGraphCanvas,
  LGraph,
  LGraphGroup,
  NODE_TITLE_HEIGHT: 30,
  NODE_SLOT_HEIGHT: 20,
  NODE_WIDGET_HEIGHT: 20,
  NODE_TEXT_SIZE: 14,
  NODE_MODES: ["Always", "On Event", "Never", "On Trigger"],
  NEVER: 2,
  ALWAYS: 0,
  INPUT: 1,
  OUTPUT: 2,
  EVENT: -1,
  ACTION: -1,
  UP: 1, DOWN: 2, LEFT: 3, RIGHT: 4, CENTER: 5,
  LINK_RENDER_MODES: ["Straight", "Linear", "Spline"],
  SPLINE_LINK: 2,
  STRAIGHT_LINK: 0,
  LINEAR_LINK: 1,
  isValidConnection() { return true; },
  registerNodeType(type, nodeClass) { registered[type] = nodeClass; },
  unregisterNodeType(type) { delete registered[type]; },
  getNodeType(type) { return registered[type]; },
  createNode(type) {
    const Klass = registered[type];
    return Klass ? new Klass() : null;
  },
  registered_node_types: registered,
  slot_types_default_in: {},
  slot_types_default_out: {},
  addNodeMethod() {},
  closeAllContextMenus() {},
  ContextMenu: class ContextMenu {
    constructor(values, options) { this.values = values; this.options = options; }
    close() {}
  },
  extendClass(target, source) { Object.assign(target.prototype, source.prototype); },
  canvas: null,
  pointerListenerAdd() {},
  pointerListenerRemove() {},
};

export function install(target = window) {
  target.LiteGraph = LiteGraph;
  target.LGraphNode = LGraphNode;
  target.LGraphCanvas = LGraphCanvas;
  target.LGraph = LGraph;
  target.LGraphGroup = LGraphGroup;
  target.LiteGraph.ContextMenu = LiteGraph.ContextMenu;
  target.ContextMenu = LiteGraph.ContextMenu;
  return LiteGraph;
}
