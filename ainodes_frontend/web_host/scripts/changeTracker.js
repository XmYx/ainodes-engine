/* Stand-in for scripts/changeTracker.js - undo/redo bookkeeping aiNodes owns. */
export class ChangeTracker {
  static init() {}
  constructor() { this.activeState = {}; }
  checkState() {}
  beforeChange() {}
  afterChange() {}
  store() {}
  updateModified() {}
}
export const globalTracker = new ChangeTracker();
