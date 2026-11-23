"""Run ComfyUI's own HTTP server on loopback, to serve node JavaScript.

A custom node pack's widgets are ES modules under its `WEB_DIRECTORY`, and
they import siblings with paths like `../../scripts/app.js`. Serving them from
`file://` does not work - module imports are subject to CORS - so they need a
real origin. ComfyUI already has one: `PromptServer` serves every pack at
`/extensions/<pack>/`, so aiNodes starts that same server rather than
inventing a second one.

Two things make this safe to do from a desktop app:

* it binds **127.0.0.1** on an ephemeral port, never a public interface;
* the prompt worker thread is never started, so `/api/prompt` can enqueue but
  nothing executes - aiNodes runs graphs itself.

Our own stub `/scripts/*.js` routes are registered *before* `add_routes()`,
because `add_routes()` ends with `web.static('/', web_root)` and aiohttp
resolves in registration order - the stubs have to be in front of the real
frontend or the packs would pull in the whole ComfyUI editor.
"""
import asyncio
import json
import logging
import os
import sys
import threading

logger = logging.getLogger(__name__)

HERE = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(os.path.dirname(HERE), "web_host")

HOST = "127.0.0.1"

#: Frontend modules aiNodes serves in place of ComfyUI's own, so that a pack's
#: extension links against this small surface instead of booting the editor.
STUB_MODULES = (
    "app", "api", "widgets", "ui", "utils", "domWidget", "litegraph",
    "widgetInputs", "changeTracker", "pnginfo", "logging",
)

#: Latest widget values pushed by each embedded page, keyed by instance id.
#: The page posts on every change, so Python always holds the current values
#: and node execution never has to wait on an async round trip to the view.
WIDGET_STATE = {}


#: Which of an instance's pushed keys are the node's *declared* (Python-side)
#: widgets. JS edits to those go back into aiNodes' native Qt widgets rather
#: than straight into the node call.
WIDGET_DECLARED = {}

#: Values handed to a page when it loads - the node's current native widget
#: values plus any saved JS-only ones - applied before onConfigure.
INITIAL_VALUES = {}


def widget_values(instance):
    return dict(WIDGET_STATE.get(str(instance), {}))


def declared_names(instance):
    return set(WIDGET_DECLARED.get(str(instance), ()))


def js_only_values(instance):
    """Pushed values for widgets that exist only on the JS side."""
    declared = declared_names(instance)
    return {k: v for k, v in widget_values(instance).items() if k not in declared}


def set_initial_values(instance, values):
    INITIAL_VALUES[str(instance)] = dict(values or {})


def forget_instance(instance):
    key = str(instance)
    WIDGET_STATE.pop(key, None)
    WIDGET_DECLARED.pop(key, None)
    INITIAL_VALUES.pop(key, None)


_state = {
    "started": False,
    "port": None,
    "thread": None,
    "loop": None,
    "error": None,
}


def is_running():
    return bool(_state["started"] and _state["port"])


def port():
    return _state["port"]


def base_url():
    if not is_running():
        return None
    return f"http://{HOST}:{_state['port']}"


def last_error():
    return _state["error"]


def _stub_routes():
    """Explicit routes that must beat ComfyUI's static frontend."""
    from aiohttp import web

    routes = web.RouteTableDef()

    @routes.get("/ainodes/host.html")
    async def host_page(request):
        return web.FileResponse(os.path.join(WEB_DIR, "host.html"))

    @routes.get("/ainodes/host.js")
    async def host_script(request):
        return web.FileResponse(os.path.join(WEB_DIR, "host.js"),
                                headers={"Content-Type": "text/javascript"})

    @routes.get("/ainodes/host.css")
    async def host_style(request):
        return web.FileResponse(os.path.join(WEB_DIR, "host.css"))

    # The frontend surface a pack's extension expects to import.
    # These have to be explicit routes registered before ComfyUI's
    # web.static('/'), or the real frontend's modules would be served instead
    # and boot the whole editor inside the panel.
    def make_handler(module_name):
        async def handler(request):
            path = os.path.join(WEB_DIR, "scripts", f"{module_name}.js")
            if not os.path.isfile(path):
                raise web.HTTPNotFound()
            return web.FileResponse(
                path, headers={"Content-Type": "text/javascript"})
        return handler

    for name in STUB_MODULES:
        routes.get(f"/scripts/{name}.js")(make_handler(name))
        # packs also import these as ../../extensions/core/<name>.js
        routes.get(f"/extensions/core/{name}.js")(make_handler(name))

    @routes.post("/ainodes/widgets/{instance}")
    async def push_widgets(request):
        instance = request.match_info["instance"]
        try:
            payload = await request.json()
        except Exception:
            raise web.HTTPBadRequest()
        values = payload.get("values")
        if isinstance(values, dict):
            merged = dict(WIDGET_STATE.get(str(instance), {}))
            merged.update(values)
            WIDGET_STATE[str(instance)] = merged
        declared = payload.get("declared")
        if isinstance(declared, list):
            known = WIDGET_DECLARED.setdefault(str(instance), set())
            known.update(str(name) for name in declared)
        return web.json_response({"ok": True, "count": len(values or {})})

    @routes.get("/ainodes/widgets/{instance}/initial")
    async def initial_widgets(request):
        return web.json_response(
            INITIAL_VALUES.get(request.match_info["instance"], {}))

    @routes.get("/ainodes/widgets/{instance}")
    async def read_widgets(request):
        return web.json_response(widget_values(request.match_info["instance"]))

    @routes.get("/ainodes/extensions.json")
    async def extensions(request):
        """Which JavaScript files exist, per pack, for a given node class."""
        node_key = request.query.get("node")
        return web.json_response(extension_urls(node_key))

    return routes


def extension_urls(node_key=None):
    """`{"packs": [{"name", "files": [url, ...]}], "node": key}`.

    When `node_key` is given and its class can be traced back to a pack with a
    web directory, that pack is listed first - its extension is the one most
    likely to own the node's widgets.
    """
    import glob

    try:
        import nodes
    except ImportError:
        return {"node": node_key, "packs": []}

    web_dirs = dict(getattr(nodes, "EXTENSION_WEB_DIRS", {}) or {})
    owner = pack_for_node(node_key) if node_key else None

    packs = []
    for name, directory in web_dirs.items():
        files = sorted(glob.glob(os.path.join(directory, "**", "*.js"),
                                 recursive=True))
        urls = []
        for path in files:
            relative = os.path.relpath(path, directory).replace(os.sep, "/")
            # Minified bundles and source maps are not extension entry points
            if relative.endswith(".min.js"):
                continue
            urls.append(f"/extensions/{name}/{relative}")
        if urls:
            packs.append({"name": name, "files": urls,
                          "owner": name == owner})

    packs.sort(key=lambda pack: (not pack["owner"], pack["name"]))
    return {"node": node_key, "packs": packs, "owner": owner}


def pack_for_node(node_key):
    """Which custom node pack defined this class, or ``None`` for a core node.

    ComfyUI imports a pack's modules under a spec whose name is the module's
    absolute *path* (``/.../custom_nodes/comfyui-kjnodes/nodes``), so the pack
    is found by asking which ``EXTENSION_WEB_DIRS`` entry the defining file
    sits under - not by splitting ``__module__`` on dots, which only works for
    ordinary packages.
    """
    try:
        import nodes
    except ImportError:
        return None
    node_class = getattr(nodes, "NODE_CLASS_MAPPINGS", {}).get(node_key)
    if node_class is None:
        return None

    source = _class_file(node_class)
    if not source:
        return None

    web_dirs = getattr(nodes, "EXTENSION_WEB_DIRS", {}) or {}
    best = None
    for name, web_dir in web_dirs.items():
        root = _pack_root(name, web_dir)
        if root and _is_inside(source, root):
            # Prefer the deepest matching root, so a pack nested inside
            # another's directory still wins.
            if best is None or len(root) > len(best[1]):
                best = (name, root)
    return best[0] if best else None


def _class_file(node_class):
    """The file a node class was defined in, however ComfyUI imported it."""
    import inspect

    try:
        path = inspect.getfile(node_class)
        if path:
            return os.path.abspath(path)
    except (TypeError, OSError):
        pass
    # ComfyUI's loader uses the module's absolute path as its name
    module_name = getattr(node_class, "__module__", "") or ""
    if os.path.isabs(module_name):
        return os.path.abspath(module_name)
    module = sys.modules.get(module_name)
    path = getattr(module, "__file__", None)
    return os.path.abspath(path) if path else None


def _comfy_root():
    from ainodes_frontend.comfy_fns import comfy_bootstrap

    return comfy_bootstrap.COMFY_PATH


def _pack_root(name, web_dir):
    """The pack directory for a web dir, e.g. .../custom_nodes/<name>."""
    comfy_root = _comfy_root()
    if comfy_root:
        candidate = os.path.join(comfy_root, "custom_nodes", name)
        if os.path.isdir(candidate):
            return os.path.abspath(candidate)
    # rgthree serves web/comfyui, kjnodes serves web - walk up to the pack
    current = os.path.abspath(web_dir)
    for _ in range(4):
        parent = os.path.dirname(current)
        if os.path.basename(parent) == "custom_nodes":
            return current
        if parent == current:
            break
        current = parent
    return os.path.abspath(web_dir)


def _is_inside(path, directory):
    try:
        return os.path.commonpath([path, directory]) == directory
    except ValueError:
        return False


def start(timeout=20.0):
    """Start the server in a background thread. Returns the base URL or None."""
    if is_running():
        return base_url()
    if _state["thread"] is not None:
        return None

    from ainodes_frontend.comfy_fns import comfy_bootstrap

    server = comfy_bootstrap.PROMPT_SERVER
    if server is None:
        _state["error"] = "ComfyUI PromptServer was not created"
        logger.warning(_state["error"])
        return None

    ready = threading.Event()

    def run():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        _state["loop"] = loop
        try:
            loop.run_until_complete(_serve(server, ready))
            loop.run_forever()
        except Exception as exc:  # pragma: no cover - startup failures only
            _state["error"] = f"{type(exc).__name__}: {exc}"
            logger.warning("ComfyUI web host failed: %s", exc)
            ready.set()

    thread = threading.Thread(target=run, name="ainodes-comfy-web",
                              daemon=True)
    _state["thread"] = thread
    thread.start()

    if not ready.wait(timeout):
        _state["error"] = "timed out waiting for the ComfyUI web host"
        logger.warning(_state["error"])
        return None
    return base_url()


async def _serve(server, ready):
    from aiohttp import web

    try:
        server.app.add_routes(_stub_routes())
        server.add_routes()
        await server.setup()

        runner = web.AppRunner(server.app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, HOST, 0)
        await site.start()

        bound = None
        for socket in getattr(site, "_server", None).sockets or []:
            bound = socket.getsockname()[1]
            break
        if bound is None:  # pragma: no cover
            raise RuntimeError("the server started but reported no port")

        _state["port"] = bound
        _state["started"] = True
        logger.info("ComfyUI web host on %s", base_url())
    except Exception as exc:
        _state["error"] = f"{type(exc).__name__}: {exc}"
        logger.warning("ComfyUI web host failed to bind: %s", exc)
    finally:
        ready.set()


def node_url(node_key, theme="dark", palette=None):
    """The per-node page URL for a QWebEngineView."""
    if not is_running():
        return None
    from urllib.parse import quote, urlencode

    query = {"node": node_key, "theme": theme}
    if palette:
        query["palette"] = json.dumps(palette, separators=(",", ":"))
    return f"{base_url()}/ainodes/host.html?{urlencode(query, quote_via=quote)}"
