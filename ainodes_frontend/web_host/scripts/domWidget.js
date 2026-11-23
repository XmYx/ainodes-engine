/* Stand-in for scripts/domWidget.js. Packs import these types for
 * node.addDOMWidget(); the real behaviour (positioning an HTML element over
 * the litegraph canvas) is unnecessary here because the panel *is* HTML. */

export class DOMWidgetImpl {
  constructor(options = {}) { Object.assign(this, options); }
  draw() {}
  computeLayoutSize() { return { minHeight: 50, minWidth: 100 }; }
  onRemove() {}
}

export class ComponentWidgetImpl extends DOMWidgetImpl {}
export function useChainCallback(original, next) {
  return function (...args) {
    original?.apply(this, args);
    return next.apply(this, args);
  };
}
export const isDOMWidget = (widget) => Boolean(widget && widget.element);
export const isComponentWidget = () => false;
