/* Stand-in for extensions/core/widgetInputs.js.
 *
 * VideoHelperSuite and others import these to convert a widget into an input
 * socket. aiNodes has no canvas here, so the conversion is a no-op - the
 * widget simply stays a widget.
 */
export const CONVERTED_TYPE = "converted-widget";

export function getWidgetConfig(slot) {
  return slot?.widget?.[CONVERTED_TYPE] || ["*", {}];
}
export function setWidgetConfig() {}
export function mergeIfValid() { return { customConfig: {} }; }
export function convertToInput() { return null; }
export function convertToWidget() {}
export function getConfig(name) { void name; return undefined; }
export function isConvertedWidget(widget) {
  return widget?.type === CONVERTED_TYPE;
}
export function hideWidget() {}
export function showWidget() {}
export const useNodeWidgetsStore = () => ({});
