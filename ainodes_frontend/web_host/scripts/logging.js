/* Stand-in for scripts/logging.js. */
export class ComfyLogging {
  constructor() { this.entries = []; }
  addEntry(source, type, ...args) { this.entries.push({ source, type, args }); }
  log(...args) { console.log("[comfy]", ...args); }
  catchUnhandled() {}
  clear() { this.entries.length = 0; }
}
export const logging = new ComfyLogging();
