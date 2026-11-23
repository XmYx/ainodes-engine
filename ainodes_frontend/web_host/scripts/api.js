/* Stand-in for ComfyUI's scripts/api.js.
 *
 * The real `api` talks to the same server this page is served from, so most
 * of it can simply be honest: fetchApi really does reach ComfyUI. Only the
 * websocket side is stubbed, because aiNodes executes nodes in-process and
 * there is no prompt to report progress for.
 */

class ComfyApiStub extends EventTarget {
  constructor() {
    super();
    this.api_host = location.host;
    this.api_base = "";
    this.initialClientId = null;
    this.clientId = undefined;
  }

  apiURL(route) {
    return this.api_base + "/api" + route;
  }

  fileURL(route) {
    return this.api_base + route;
  }

  fetchApi(route, options) {
    return fetch(this.apiURL(route), options);
  }

  async getNodeDefs() {
    const response = await this.fetchApi("/object_info");
    return await response.json();
  }

  async getExtensions() {
    return [];
  }

  async getSetting(id) { void id; return undefined; }
  async storeSetting() {}
  async getUserData() { return new Response("{}", { status: 404 }); }
  async storeUserData() { return new Response("{}"); }
  async listUserDataFullInfo() { return []; }

  addEventListener(type, callback, options) {
    super.addEventListener(type, callback, options);
  }

  init() {}
}

export const api = new ComfyApiStub();
export default api;
