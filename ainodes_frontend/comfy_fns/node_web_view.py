"""The embedded browser panel that hosts a node's JavaScript widgets.

One `QWebEngineView` per node, pointed at the loopback page from
`comfy_web_host`, which runs the pack's own extension against a litegraph-
shaped stub and renders whatever widgets it produces.

Two things shape the design:

* **Cost.** A Chromium view is tens of megabytes. With over a thousand
  adaptable node classes, a view is created lazily - only when the panel is
  expanded - torn down when collapsed, and capped by `MAX_LIVE_VIEWS`.
* **QGraphicsProxyWidget.** A node's content widget lives inside a
  `QGraphicsScene`, and `QWebEngineView` has a long history of not painting
  there, because it wants its own native surface. So the panel can run either
  embedded or detached, and falls back to detached on its own if the embedded
  surface never paints.
"""
import json
import logging

from qtpy import QtCore, QtWidgets
from qtpy.QtCore import Qt, Signal

logger = logging.getLogger(__name__)

#: How many Chromium views may exist at once before new panels refuse to open.
MAX_LIVE_VIEWS = 12

_live_views = []

WEBENGINE_ERROR = None


def webengine_available():
    """``True`` when PyQt6-WebEngine can actually be imported."""
    global WEBENGINE_ERROR
    try:
        from qtpy import QtWebEngineWidgets  # noqa: F401

        return True
    except Exception as exc:
        WEBENGINE_ERROR = f"{type(exc).__name__}: {exc}"
        return False


def preload():
    """Import WebEngine before the QApplication exists.

    Qt requires `QtWebEngineWidgets` to be imported before a `QCoreApplication`
    is constructed; doing it later aborts the process. main.py calls this.
    """
    return webengine_available()


PALETTE_KEYS = ("field", "field_text", "field_border", "node_title_text",
                "accent", "accent_text", "surface_alt", "border", "text_dim")


def theme_palette():
    """The colours the panel page needs, from the active aiNodes theme.

    The page background is set explicitly to the node body colour, made
    opaque: a transparent Chromium page composites onto white in several
    configurations, which left white labels on a white panel.
    """
    try:
        from ainodes_frontend.base import theme
    except Exception:
        return {}
    colors = {key: theme.color(key).name() for key in PALETTE_KEYS}
    body = theme.color("node_bg")
    colors["panel_bg"] = body.name()  # .name() drops alpha: opaque on purpose
    return colors


def live_view_count():
    return len([view for view in _live_views if view is not None])


class ComfyNodeWebPanel(QtWidgets.QWidget):
    """Collapsible host for one node's JS widgets."""

    valuesChanged = Signal(dict)

    def __init__(self, node_key, instance, parent=None, height=260,
                 detached=False, palette=None, load_all_packs=False,
                 initial_values=None):
        super().__init__(parent)
        self.node_key = node_key
        self.instance = str(instance)
        self.view_height = int(height)
        self.detached = bool(detached)
        self.palette_colors = palette or theme_palette()
        self.load_all_packs = bool(load_all_packs)
        # callable returning {name: value} for the node's current state; read
        # each time the page is (re)created so it starts from what the user
        # sees, not from the class defaults
        self.initial_values = initial_values

        self._view = None
        self._window = None
        self._values = {}

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        header = QtWidgets.QHBoxLayout()
        self.toggle_button = QtWidgets.QPushButton("JS widgets")
        self.toggle_button.setCheckable(True)
        self.toggle_button.setToolTip(
            "Run this pack's JavaScript extension and show the widgets it adds.\n"
            "The panel is a real browser view, so canvases and custom editors\n"
            "appear as themselves."
        )
        self.toggle_button.toggled.connect(self.set_expanded)
        header.addWidget(self.toggle_button)

        self.popout_button = QtWidgets.QPushButton("⇱")
        self.popout_button.setFixedWidth(24)
        self.popout_button.setToolTip("Open the widgets in a separate window")
        self.popout_button.clicked.connect(self.open_detached)
        header.addWidget(self.popout_button)
        layout.addLayout(header)

        self.container = QtWidgets.QWidget(self)
        self.container_layout = QtWidgets.QVBoxLayout(self.container)
        self.container_layout.setContentsMargins(0, 0, 0, 0)
        self.container.setVisible(False)
        self.container.setMinimumHeight(self.view_height)
        layout.addWidget(self.container)

        self._poll = QtCore.QTimer(self)
        self._poll.setInterval(400)
        self._poll.timeout.connect(self._read_values)

    # ------------------------------------------------------------- lifecycle
    def set_expanded(self, expanded):
        if expanded:
            if not self._ensure_view():
                self.toggle_button.setChecked(False)
                return
            self.container.setVisible(not self.detached)
            self._poll.start()
        else:
            self._poll.stop()
            self.container.setVisible(False)
            self.teardown()

    def _url(self):
        from ainodes_frontend.comfy_fns import comfy_web_host

        base = comfy_web_host.node_url(self.node_key,
                                      palette=self.palette_colors)
        if base is None:
            return None
        extra = f"&instance={self.instance}"
        if self.load_all_packs:
            extra += "&all=1"
        return base + extra

    def _ensure_view(self):
        if self._view is not None:
            return True

        from ainodes_frontend.comfy_fns import comfy_web_host

        if not comfy_web_host.is_running():
            self._message(
                "The ComfyUI web host is not running.\n"
                + (comfy_web_host.last_error() or
                   "Start aiNodes without --no-comfy-web to enable it.")
            )
            return False

        if not webengine_available():
            self._message(
                "PyQt6-WebEngine is not installed, so JS widgets cannot be "
                "shown.\n    pip install PyQt6-WebEngine\n"
                + (WEBENGINE_ERROR or "")
            )
            return False

        if live_view_count() >= MAX_LIVE_VIEWS:
            self._message(
                f"{MAX_LIVE_VIEWS} JS widget panels are already open. "
                "Collapse one before opening another."
            )
            return False

        if callable(self.initial_values):
            try:
                comfy_web_host.set_initial_values(self.instance,
                                                  self.initial_values())
            except Exception as exc:
                print(f"[js widgets] {self.node_key}: initial values: {exc}")

        url = self._url()
        if url is None:
            self._message("No URL for the ComfyUI web host.")
            return False

        from qtpy.QtWebEngineWidgets import QWebEngineView

        self._view = QWebEngineView()
        self._view.setMinimumHeight(self.view_height)
        self._view.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
        page = self._view.page()
        try:
            from qtpy.QtGui import QColor

            # Let the node body show through instead of Chromium's white.
            page.setBackgroundColor(QColor(0, 0, 0, 0))
        except Exception:
            pass
        self._view.loadFinished.connect(self._on_load_finished)
        self._view.setUrl(QtCore.QUrl(url))
        _live_views.append(self._view)

        if self.detached:
            self._show_window()
        else:
            self.container_layout.addWidget(self._view)
        return True

    def _show_window(self):
        if self._window is None:
            self._window = QtWidgets.QWidget()
            self._window.setWindowTitle(f"{self.node_key} - JS widgets")
            self._window.resize(460, max(360, self.view_height))
            QtWidgets.QVBoxLayout(self._window).setContentsMargins(0, 0, 0, 0)
        self._window.layout().addWidget(self._view)
        self._window.show()
        self._window.raise_()

    def open_detached(self):
        """Move the panel into its own window (also the embedded fallback)."""
        self.detached = True
        if not self._ensure_view():
            return
        self.container.setVisible(False)
        self._show_window()
        self.toggle_button.setChecked(True)
        self._poll.start()

    def teardown(self):
        self._poll.stop()
        if self._view is not None:
            try:
                _live_views.remove(self._view)
            except ValueError:
                pass
            self._view.setParent(None)
            self._view.deleteLater()
            self._view = None
        if self._window is not None:
            self._window.close()
            self._window.deleteLater()
            self._window = None

    def closeEvent(self, event):
        self.teardown()
        super().closeEvent(event)

    # ---------------------------------------------------------------- values
    def _on_load_finished(self, ok):
        if not ok:
            self._message(f"Could not load the widget page for {self.node_key}.")
            return
        if self._values:
            self.set_values(self._values)
        self._read_values()

    def _read_values(self):
        from ainodes_frontend.comfy_fns import comfy_web_host

        values = comfy_web_host.widget_values(self.instance)
        if values and values != self._values:
            self._values = values
            self.valuesChanged.emit(dict(values))

    def values(self):
        """The widget values the page last reported."""
        self._read_values()
        return dict(self._values)

    def set_values(self, values):
        """Push saved values back into the page."""
        self._values = dict(values or {})
        if self._view is None:
            return
        payload = json.dumps(self._values)
        self._view.page().runJavaScript(
            f"window.ainodes && window.ainodes.setValues({payload});")

    def request_report(self, callback):
        """Ask the page what it loaded; used by the diagnostics action."""
        if self._view is None:
            callback(None)
            return
        self._view.page().runJavaScript(
            "window.ainodes ? JSON.stringify(window.ainodes.report()) : null",
            lambda result: callback(json.loads(result) if result else None))

    # ------------------------------------------------------------- reporting
    def _message(self, text):
        label = QtWidgets.QLabel(text, self.container)
        label.setWordWrap(True)
        label.setStyleSheet("font-size: 10px;")
        self.container_layout.addWidget(label)
        self.container.setVisible(True)
        self.container.setMinimumHeight(0)
        print(f"[js widgets] {self.node_key}: {text}")

    # --------------------------------------------------------- serialisation
    def serialize(self):
        return {"js_widget_values": self.values(), "expanded":
                bool(self.toggle_button.isChecked())}

    def deserialize(self, data):
        values = (data or {}).get("js_widget_values")
        if values:
            self.set_values(values)
        return True
