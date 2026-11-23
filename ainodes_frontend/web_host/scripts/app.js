/* Minimal stand-in for ComfyUI's scripts/app.js.
 *
 * A custom node pack's extension imports `app` from here and calls
 * `app.registerExtension({...})`. The real module boots the whole ComfyUI
 * editor - canvas, stores, router - which is not what we want inside a 400px
 * panel on one node, so this provides only the surface extensions actually
 * touch. Anything missing shows up as a load error for that extension and is
 * reported in the panel rather than failing silently.
 */

import { install as installLiteGraph } from "./litegraph.js";

// Packs touch the globals at module top level, so they must exist before any
// extension is imported. host.js imports this module first, which guarantees
// it runs before the dynamic import() of a pack's files.
installLiteGraph(window);

export const ANIM_PREVIEW_WIDGET = "$$ainodes-anim-preview";

class ComfyAppStub {
  constructor() {
    this.extensions = [];
    this.nodeOutputs = {};
    this.nodePreviewImages = {};
    this.graph = {
      _nodes: [],
      setDirtyCanvas() {},
      change() {},
      add(node) { this._nodes.push(node); return node; },
      remove() {},
      getNodeById() { return null; },
    };
    // Packs bind listeners to the canvas element itself, so it has to be a
    // real element even though nothing draws on it.
    this.canvasEl = document.createElement("canvas");
    this.canvas = {
      canvas: this.canvasEl,
      ds: { scale: 1, offset: [0, 0], convertOffsetToCanvas: (p) => p,
            convertCanvasToOffset: (p) => p },
      setDirty(fg, bg) { void fg; void bg; },
      draw() {},
      graph: this.graph,
      selected_nodes: {},
      getCanvasMenuOptions() { return []; },
    };
    this.ui = {
      settings: {
        getSettingValue(id, fallback) { void id; return fallback; },
        async setSettingValue() {},
        addSetting() {},
      },
      dialog: { show(text) { window.ainodes?.log("dialog: " + text); } },
      menuContainer: null,
    };
    this.extensionManager = {
      registerSidebarTab() {},
      command: { execute() {} },
      setting: { get(id) { void id; return undefined; }, set() {} },
      toast: { add(message) { window.ainodes?.log("toast: " + JSON.stringify(message)); } },
    };
    this.widgets = {};
    this.runningNodeId = null;
    this.lastNodeErrors = null;
  }

  registerExtension(extension) {
    if (!extension || !extension.name) {
      throw new Error("registerExtension needs a name");
    }
    this.extensions.push(extension);
    return extension;
  }

  async queuePrompt() {
    window.ainodes?.log("queuePrompt() ignored: aiNodes runs the graph itself");
    return { node_errors: {} };
  }

  getPreviewFormatParam() { return ""; }
  getRandParam() { return ""; }
  clientPosToCanvasPos(pos) { return pos; }
  canvasPosToClientPos(pos) { return pos; }
  async refreshComboInNodes() {}
}

export const app = new ComfyAppStub();
export const ComfyApp = ComfyAppStub;
export default app;
