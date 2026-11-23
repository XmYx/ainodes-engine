/* Stand-in for ComfyUI's scripts/ui.js - $el and ComfyDialog are what packs use. */

export function $el(tag, propsOrChildren, children) {
  const parts = tag.split(".");
  const [tagName, ...classes] = parts[0].split("#").length > 1 ? [parts[0]] : parts;
  let name = tagName;
  let id = null;
  if (name.includes("#")) {
    const bits = name.split("#");
    name = bits[0];
    id = bits[1];
  }
  const element = document.createElement(name || "div");
  if (id) element.id = id;
  if (classes.length) element.classList.add(...classes.filter(Boolean));

  let props = propsOrChildren;
  let kids = children;
  if (Array.isArray(propsOrChildren)) {
    kids = propsOrChildren;
    props = null;
  }

  if (props) {
    const { parent, $: callback, dataset, style, ...rest } = props;
    if (dataset) Object.assign(element.dataset, dataset);
    if (style) Object.assign(element.style, style);
    for (const [key, value] of Object.entries(rest)) {
      if (key === "textContent" || key === "innerHTML" || key in element) {
        element[key] = value;
      } else {
        element.setAttribute(key, value);
      }
    }
    if (parent) parent.append(element);
    if (callback) callback(element);
  }

  for (const child of kids || []) {
    if (child == null) continue;
    element.append(child.nodeType ? child : document.createTextNode(String(child)));
  }
  return element;
}

export class ComfyDialog {
  constructor() {
    this.element = $el("div.ainodes-dialog", { style: { display: "none" } });
    document.body.append(this.element);
  }
  show(html) {
    this.element.style.display = "block";
    if (typeof html === "string") this.element.innerHTML = html;
    else if (html) this.element.append(html);
  }
  close() { this.element.style.display = "none"; }
}

export class ComfyUI {}
