<h1>aiNodes Engine</h1>

<p>aiNodes is a Python/Qt desktop node editor for diffusion models, with a live,
user-declared execution chain, a Python code editor node, and plug-in support.
It borrows a great deal from ComfyUI and other open-source projects - and now it
can borrow their <em>nodes</em> too: point it at a ComfyUI checkout and every node
class ComfyUI has loaded, custom node packs included, shows up as an aiNodes node.</p>

<p align="center">
  <img src="docs/screenshots/comfyui-dark.png" alt="A ComfyUI txt2img graph running inside aiNodes, dark theme" width="100%">
  <br>
  <em>A ComfyUI txt2img graph - Load Checkpoint, CLIP Text Encode, KSampler, VAE Decode, Save Image - built from adapted ComfyUI nodes.</em>
</p>

<p align="center">
  <img src="docs/screenshots/comfyui-light.png" alt="The same graph in the light theme" width="100%">
  <br>
  <em>The same graph in the light theme. Both themes come from one palette, canvas included.</em>
</p>

## 💖 Support the project

Please consider starring, or contributing to the project. Updates are frequent, and
the more time I can spare on the project, the greater things can be implemented.
Thank you for being here!

## 📚 Table of Contents

- [Install](#-install)
- [Running](#-running)
- [ComfyUI interop](#-comfyui-interop)
- [Themes](#-themes)
- [Hardware](#-hardware)
- [Cache and low VRAM](#-cache-and-low-vram)
- [Headless](#-headless)
- [What changed in this round](#-what-changed-in-this-round)
- [Contributing](#-contributing)
- [Features](#-features)
- [License](#-license)

<a name="-install"></a>
## 🔧 Install

**Requirements**

- Python 3.11 – 3.14
- Git
- A GPU is optional: NVIDIA (CUDA), AMD (ROCm), Intel (XPU) and Apple silicon
  (MPS) are all handled, and there is a CPU fallback.

**Every platform** uses the same installer:

```shell
git clone https://github.com/XmYx/ainodes-engine
cd ainodes-engine
python3 install.py            # Linux / macOS
```

```bat
git clone https://github.com/XmYx/ainodes-engine
cd ainodes-engine
install.bat                   REM Windows
```

`install.py` detects your GPU, creates `nodes_env/`, and installs the matching
PyTorch wheels. It uses [uv](https://github.com/astral-sh/uv) when it is on PATH
and falls back to pip otherwise. Useful flags:

| flag | what it does |
| --- | --- |
| `--comfy-path /path/to/ComfyUI` | use a ComfyUI you already have |
| `--with-comfy` | clone ComfyUI into `src/ComfyUI` |
| `--comfy-requirements` | also install ComfyUI's own requirements into this environment |
| `--comfy-node-requirements` | also install every ComfyUI custom node pack's requirements |
| `--torch-backend cpu\|cu128\|cu130\|rocm\|xpu\|mps` | force a wheel set instead of detecting |
| `--optional` | install `requirements-optional.txt` too |
| `--system` | install into the current interpreter instead of a venv |

`install.sh` / `install.bat` are thin wrappers around it.

<a name="-running"></a>
## ▶️ Running

```shell
./ainodes.sh                  # Linux / macOS
ainodes.bat                   REM Windows
```

or directly:

```shell
./nodes_env/bin/python main.py
```

`python main.py --help` lists everything. The flags worth knowing:

```
--theme dark|light|system      colour theme
--device cuda|rocm|xpu|mps|cpu  accelerator (default: auto)
--comfy-path PATH              which ComfyUI to borrow nodes from
--no-comfy                     start without ComfyUI nodes
--open GRAPH                   open a graph at startup
--headless --run GRAPH         execute a graph with no window
--screenshot FILE              save a screenshot once the window is up
--vram low|medium|high         ComfyUI's VRAM state
--cache-lru N                  bound the node output cache to N entries
--js-widgets embedded|detached where nodes show their pack's JS widgets
--no-comfy-web                 no loopback server, so no JS widget panels
--report-js-widgets            list widgets custom node packs declare in JS
```

Open **File → Example Graphs** for somewhere to start, and
`example_graphs/base/comfyui_txt2img.json` for the ComfyUI graph in the
screenshots above.

<a name="-comfyui-interop"></a>
## 🧩 ComfyUI interop

aiNodes finds ComfyUI in this order:

1. `--comfy-path`
2. `$AINODES_COMFYUI_PATH` or `$COMFYUI_PATH`
3. `comfyui_path:` in `config/comfy.yaml` (written by `install.py`)
4. `./src/ComfyUI`, then `../ComfyUI`, `~/ComfyUI`, `~/ai/ComfyUI`

Everything in ComfyUI's `NODE_CLASS_MAPPINGS` is then wrapped as an aiNodes node
under the **ComfyUI** category: ports for the data types, real Qt widgets for the
declared inputs, combo boxes for the choice lists, a file picker for
`image_upload` inputs, and a fixed/increment/decrement/randomize control for
`control_after_generate` seeds. Both the classic V1 node layout and the newer V3
schema classes work, async node functions are awaited, and `{"ui": ...}` results
are kept.

Verified here against **ComfyUI 0.44.2**: 1085 node classes adapted, including the
custom node packs installed in that checkout.

### JavaScript widgets

Many custom node packs add widgets from JavaScript - spline and point editors,
video previews, upload buttons, path pickers - which ComfyUI's Python side
knows nothing about. aiNodes runs that JavaScript for real: a node whose class
comes from a pack with a web extension gets a **JS widgets** panel, a small
embedded browser view that loads the pack's own extension files and renders the
widgets it creates, right on the node.

<p align="center">
  <img src="docs/screenshots/js-widgets-dark.png" alt="KJNodes' spline editor and VideoHelperSuite's upload widgets running inside aiNodes nodes" width="100%">
  <br>
  <em>KJNodes' Spline Editor and VideoHelperSuite's Load Video, each running its pack's own JavaScript inside an aiNodes node.</em>
</p>

How it works:

- aiNodes starts ComfyUI's own `PromptServer` on **127.0.0.1** (an ephemeral
  port, never a public interface; the prompt worker is never started, so
  nothing queued through its API runs). That gives the packs a real origin, and
  their files are served from their usual `/extensions/<pack>/` paths.
- Instead of ComfyUI's full editor, the panel serves a small stand-in for the
  frontend surface extensions actually use - `app.registerExtension`, `api`,
  `ComfyWidgets`, the litegraph globals, `window.comfyAPI` - from
  `ainodes_frontend/web_host/`.
- It replays ComfyUI's node lifecycle in the same order ComfyUI does:
  `init`, `beforeRegisterNodeDef`, declared widgets, `onNodeCreated`,
  `nodeCreated`, `setup`, then restoring saved values and `onConfigure`.
- DOM widgets appear as themselves; widgets that paint themselves with
  litegraph's `draw()`/`mouse()` get their own canvas.
- Values flow both ways. When a pack's JS writes one of the node's declared
  inputs (the spline editor stores its curve in `coordinates`), the change is
  mirrored into aiNodes' native widget, so it is visible, saved with the graph,
  and passed to the node function. Values that only exist in JS are passed
  through when the function accepts them.

Open the panel with the **JS widgets** button on the node, or `⇱` to put it in
its own window. `--js-widgets detached` makes that the default, and
`--no-comfy-web` turns the whole thing off. Chromium views are not cheap, so
panels are created only when expanded, destroyed when collapsed, and capped at
twelve at once.

**Coverage, measured, not estimated.** On the ComfyUI 0.44.2 install this was built
against, 350 node classes trace back to a pack with a web extension. Every one
of them was opened in the panel: the host started on all 350, and **36 got JS
widgets**, 18 of them DOM widgets. Most pack nodes simply add none from
JavaScript - 217 of KJNodes' 235 are plain Python nodes.

| pack | nodes | with JS widgets | DOM widgets |
| --- | ---: | ---: | ---: |
| comfyui-kjnodes | 235 | 18 | 5 |
| comfyui-videohelpersuite | 40 | 12 | 10 |
| comfyui-webstudio | 26 | 0 | 0 |
| rgthree-comfy | 24 | 4 | 2 |
| ComfyUI-Chibi-Nodes | 19 | 1 | 0 |
| comfyui-llm-session | 5 | 0 | 0 |
| comfyui-model-map | 1 | 1 | 1 |

That is not the same as "36 out of a known total": nothing tells aiNodes which
nodes *should* have JS widgets, so a node whose extension fails quietly looks
the same as one with none. The rgthree numbers in particular are low for the
reason below.

What does not work, and why:

- **Canvas-editor extensions.** Hooks that patch ComfyUI's graph editor itself
  - context menus, node swapping, link rerouting - have nothing to attach to in
  a one-node panel. They fail their `setup` and are listed in the panel's notes;
  they never affected a node's own widgets.
- **Packs that replace the node class wholesale.** rgthree swaps in its own
  constructor through an override registry inside its codebase; aiNodes
  instantiates classes registered with `LiteGraph.registerNodeType`, but that
  registry is not reached, so nodes like *Seed (rgthree)* or *Power Lora
  Loader* get no JS widgets.
- **Anything needing the full editor or the server's execution events** - live
  previews pushed over the websocket while a prompt runs, for instance. aiNodes
  executes nodes in-process, so there is no prompt to report on.

The static scan from the previous round (`--report-js-widgets`) is still there,
and is what nodes fall back to when PyQt6-WebEngine is missing or the web host
is disabled: plain value fields for the widgets it can attribute.

ComfyUI custom nodes often need third-party packages. Install them into the same
environment the way the console tells you to, or run
`python install.py --comfy-node-requirements` once.

<a name="-themes"></a>
## 🎨 Themes

Dark and light, both built from a single palette in
`ainodes_frontend/base/theme.py`. The palette drives the Qt stylesheet
(`ainodes_frontend/qss/theme.qss.tmpl`) *and* the colours the node canvas paints
with, so switching the theme recolours the graph as well as the window chrome.

Switch with `--theme`, **File → Toggle Light/Dark** (`Ctrl+Shift+T`), or
**File → Theme…**; the choice is remembered. `--theme system` follows the
desktop. A custom `ainodes_frontend/qss/<name>.qss` is appended after the
generated sheet, so you can override single rules without forking the theme.

<p align="center">
  <img src="docs/screenshots/canvas-dark.png" alt="The Canvas node" width="100%">
  <br>
  <em>The Canvas node: draw on the node, send the result downstream as an IMAGE.</em>
</p>

<a name="-hardware"></a>
## 🖥 Hardware

`ainodes_frontend/base/device.py` is the single place that decides where tensors
live. It handles NVIDIA (CUDA), AMD (ROCm - a ROCm torch build still reports its
GPUs through `torch.cuda`, so that path covers both), Intel (XPU), Apple silicon
(MPS) and CPU, and exposes `empty_cache()`, `synchronize()`, `autocast_dtype()`
and `manual_seed_all()` so nothing has to call `torch.cuda.*` directly.

Pick a device with `--device` or `$AINODES_DEVICE`; `--cpu` is shorthand.

> Tested on this machine against an NVIDIA RTX 4090 with CUDA 13.0 and torch
> 2.14. The ROCm, XPU and MPS paths are written to the same API but **have not
> been run on that hardware** - reports welcome.

<a name="-cache-and-low-vram"></a>
## 💾 Cache and low VRAM

**The cache.** ComfyUI is fast on a second run because it does not re-run a
node whose inputs have not changed - which is also why a checkpoint loader does
not re-read gigabytes from disk. aiNodes now does the same:
`comfy_fns/comfy_cache.py` keys every adapted node exactly the way ComfyUI's
`CacheKeySetInputSignature` does - class, `IS_CHANGED` / `fingerprint_inputs`,
literal inputs, and the ordered signatures of its ancestors - and serves
unchanged nodes from cache. A hit returns the *same* output objects, so a
loaded model stays the same `ModelPatcher` and `comfy.model_management` goes on
keeping it resident or evicting it under pressure, as it would inside ComfyUI.
`NOT_IDEMPOTENT` nodes and nodes with a `UNIQUE_ID` input never share an entry.

After every run, entries no open graph still uses are dropped, unreferenced
models are released and the allocator cache is emptied - ComfyUI's
between-prompts cleanup, applied across *all* open graph windows rather than
only the one that ran. `--cache-lru N` bounds the cache instead, like
ComfyUI's flag of the same name.

**Running out of memory.** `comfy_fns/comfy_memory.py` gives every adapted
node ComfyUI's fallbacks, cheapest first, when it hits an out-of-memory error:

1. ask `model_management.free_memory()` for room, the way ComfyUI does before a
   big allocation, and retry;
2. release unreferenced models, empty the allocator cache, retry;
3. use a cheaper equivalent node where one exists - `VAEDecode` becomes
   `VAEDecodeTiled`, as ComfyUI itself does;
4. split the batch and concatenate the results, halving until it fits - only
   for nodes whose outputs are per-item (images, latents, masks), never for one
   that returns a model or a conditioning;
5. step ComfyUI's VRAM state down (high → normal → low → none) and retry;
6. stop, and say what was tried and how much memory was free.

A non-memory error is never caught by any of this. ROCm and XPU builds that
report OOM as a plain `RuntimeError` are recognised by message.

`--vram low|medium|high` sets ComfyUI's VRAM state from the start.

**CPU mode** (`--cpu` / `--device cpu`) now keeps aiNodes entirely off the GPU.
That needed one extra step: ComfyUI's own `--cpu` flag is not enough, because
importing `comfy.sd` pulls in `comfy.ldm.genmo.vae.model`, which creates a CUDA
context at import time regardless. In CPU mode aiNodes hides the devices from
torch (and turns off Chromium's GPU process for the JS panels) before torch is
first imported, so no context is created at all.

<a name="-headless"></a>
## 🤖 Headless

```shell
python main.py --headless --run example_graphs/base/comfy_latent_chain.json
```

The node engine is built on `QGraphicsScene`, so a `QApplication` is always
needed; `--headless` selects Qt's `offscreen` platform plugin, which needs no
display server and works over SSH and in containers. The run reports what each
node produced:

```
[headless] loaded example_graphs/base/comfy_latent_chain.json: 2 node(s)
[headless] run finished after 0.1s (0 left)
[headless] results:
  Empty Latent Image: ok -> LATENT=latent(2, 4, 64, 64)
  Upscale Latent: ok -> LATENT=latent(2, 4, 128, 128)
```

`--run-loops N` repeats the run, `--timeout S` gives up.

There is also a smoke test that boots the whole app offscreen, checks the
themes, bootstraps ComfyUI and executes a two-node ComfyUI graph:

```shell
python tests/smoke_test.py
```

<a name="-what-changed-in-this-round"></a>
## 🛠 What changed

### November 2026: JS widgets, the ComfyUI cache, low VRAM

- **ComfyUI JavaScript widgets run on the node**, in an embedded browser
  panel, with values mirrored both ways (see
  [JavaScript widgets](#javascript-widgets)).
- **ComfyUI-compatible output cache**, so unchanged nodes - loaders above all -
  are not re-run, and cached models stay under `comfy.model_management`.
- **OOM fallbacks** borrowed from ComfyUI: free memory, tiled VAE, batch
  splitting, a lower VRAM state - in that order.
- **CPU mode really stays off the GPU**, working around a CUDA context that
  ComfyUI creates at import time.
- The old `"loader" in title` rule for which nodes re-run is gone; the cache
  decides.
- `tests/test_cache_memory.py`: 22 CPU-only tests for the cache keys (checked
  against ComfyUI's own `to_hashable`) and the fallback ladder.

### November 2026: modernisation

**It runs again on current everything.** Python 3.11–3.14, current torch, current
PyQt6/Qt 6. The pins that forced `torch==2.1.1+cu121`, `xformers==0.0.23`, a
Windows-only `stable-fast` wheel and an old numpy are gone, `requirements-linux.txt`
has been folded back into one `requirements.txt`, and the optional heavyweights
moved to `requirements-optional.txt`.

**No more hard dependency on deforum.** `from deforum.generators.comfy_utils import
ensure_comfy` at the top of `main.py` meant the app would not start without
deforum installed (#32). `ainodes_frontend/comfy_fns/comfy_bootstrap.py` does that
job itself, against whatever ComfyUI you point it at.

**A node pack that cannot import no longer takes the app down.** Each node module
is imported on its own; failures are collected and printed with the exact
`pip install` line that would fix them.

**Qt 6 leftovers fixed.** `QFontMetrics.width()`, `Qt.NoPen`/`Qt.white`,
`QFile.ReadOnly`, and the Qt 5 application attributes that Qt 6 dropped are now
either correct or skipped when the running Qt does not have them.

**basicsr is gone.** Four preprocessors only used it for `load_file_from_url`,
and basicsr no longer imports at all on torchvision ≥ 0.17. That function now
lives in `backend_helpers/download_utils.py`.

**Themes that are actually two themes** (#28), including the canvas, the console
and the node content widgets - the prompt boxes that used to render white on
white have explicit colours now.

**Canvas navigation** (#22): arrow keys pan, `+`/`-` zoom, `F` frames the graph,
`Shift+F` frames the selection, clicking the minimap jumps the view there, and a
graph fits itself to the window when you open it.

**A disconnected input says so** (#21): a required port with nothing attached now
marks the node invalid and prints which input is missing, and a run that cannot
start explains why instead of doing nothing.

**Headless / batch execution** (#20).

**An interactive Canvas node** (#12), with node-local undo/redo that no longer
deletes the node, and a bitmap that survives saving the graph.

**One installer for three platforms** (#32), replacing the Miniconda download,
the venv-inside-a-venv, `config/src.txt` cloning and the `.bat` pile.

<a name="-contributing"></a>
## 🤝 Contributing

Contributions are welcome and appreciated. If you find any bugs or issues with
the app, please open an issue or submit a pull request. `python tests/smoke_test.py`
is a quick way to check a change did not break startup.

<a name="-features"></a>
## 🙌 Features

aiNodes is an open-source desktop AI image / motion generator and editor suite,
designed to be flexible, with an Unreal-like execution chain. It supports:

- ComfyUI node interop - every node class your ComfyUI has, custom packs included
- Deforum (with [deforum-studio](https://github.com/XmYx/deforum-studio) installed)
- Stable Diffusion 1.5 / 2.x / XL, and whatever else your ComfyUI can load
- Upscalers, ControlNet, LoRAs, TI embeddings, hypernetworks
- Kandinsky
- Background separation, human matting / masking, compositing
- An interactive Canvas node
- Drag and drop (from Discord too)
- Subgraphs
- Graph saving as metadata in the image file, and loading it back
- A Python code editor / runner node
- Headless execution

This project came to life thanks to many great backend functions borrowed from
ComfyUI and adapted to work in this unique, live, controllable manner with a
strict user-declared execution chain, leading to data values that can be iterated
at different points in time in your pipeline.

<a name="-license"></a>
## 📄 License

This project is licensed under the L-GPL License. See the [LICENSE](LICENSE) file
for details.

<p align="center">
  <img src="https://img.shields.io/github/stars/XmYx/ainodes-engine" alt="Stars">
  <img src="https://img.shields.io/github/forks/XmYx/ainodes-engine" alt="Forks">
</p>

<pre><code>Mention on <a href="https://vjun.io/vdmo/node-based-stable-diffusion-toolkits-2i1j">vjun.io</a>
HU Tutorial by <a href="https://youtu.be/QD7aMacE2f4">mp3pintyo</a>
</code></pre>
