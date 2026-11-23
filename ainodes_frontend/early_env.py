"""Environment set-up that has to happen before torch is imported.

Kept free of any torch import on purpose, and deliberately outside
`ainodes_frontend.base`: importing anything from that package runs its
`__init__`, which imports the node classes and with them torch - too late.

Why it exists: asking ComfyUI for CPU mode (`args.cpu`) does not keep it off
the GPU. `comfy.sd` imports `comfy.ldm.genmo.vae.model`, which creates a CUDA
context at import time regardless of the flag - a few hundred MB of VRAM taken
from whatever else is using the card. Hiding the devices from torch before it
initialises is the only reliable way to make "CPU" mean no GPU contact at all.
"""
import os
import sys

# Variables each accelerator runtime reads to decide which devices exist.
_HIDE_DEVICES = {
    "CUDA_VISIBLE_DEVICES": "",   # NVIDIA, and ROCm builds honour it too
    "HIP_VISIBLE_DEVICES": "",    # AMD ROCm
    "ROCR_VISIBLE_DEVICES": "",   # AMD ROCm runtime
}


def wants_cpu(argv=None, environ=None):
    """``True`` when the command line or environment asks for CPU only."""
    argv = list(sys.argv[1:] if argv is None else argv)
    environ = os.environ if environ is None else environ

    if "--cpu" in argv:
        return True
    for index, arg in enumerate(argv):
        if arg == "--device" and index + 1 < len(argv):
            return argv[index + 1].lower().startswith("cpu")
        if arg.startswith("--device="):
            return arg.split("=", 1)[1].lower().startswith("cpu")
    return environ.get("AINODES_DEVICE", "").lower().startswith("cpu")


def apply(argv=None):
    """Hide accelerators from torch when CPU mode was requested.

    Returns ``True`` when it did. Has no effect once torch is imported, so it
    reports that instead of pretending.
    """
    if not wants_cpu(argv):
        return False
    if "torch" in sys.modules:
        print("[device] CPU mode requested after torch was imported; "
              "a GPU context may still be created", file=sys.stderr)
        return False
    for name, value in _HIDE_DEVICES.items():
        os.environ[name] = value
    # The embedded JS-widget panels are Chromium, which has its own GPU
    # process; keep that off the card too so CPU mode means it everywhere.
    flags = os.environ.get("QTWEBENGINE_CHROMIUM_FLAGS", "")
    if "--disable-gpu" not in flags:
        os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = (flags + " --disable-gpu").strip()
    return True
