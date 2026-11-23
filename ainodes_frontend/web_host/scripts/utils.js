/* Small helpers packs import from scripts/utils.js. */

export function applyTextReplacements(appOrText, maybeText) {
  // Real signature is (app, text); some packs pass just the text.
  return typeof appOrText === "string" ? appOrText : maybeText;
}

export function addStylesheet(urlOrImportMeta) {
  let url = urlOrImportMeta;
  if (urlOrImportMeta && urlOrImportMeta.url) {
    url = urlOrImportMeta.url.replace(/\.js$/, ".css");
  }
  if (typeof url !== "string") return;
  const link = document.createElement("link");
  link.rel = "stylesheet";
  link.href = url;
  document.head.appendChild(link);
}

export function $t(text) { return text; }
export function clone(value) {
  try { return structuredClone(value); } catch { return JSON.parse(JSON.stringify(value)); }
}
