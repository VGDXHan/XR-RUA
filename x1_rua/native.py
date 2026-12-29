"""x1_core, the C++ kinematics and collision library. Build it with native/build.sh."""

from functools import cache
from importlib.util import module_from_spec, spec_from_file_location

from .config import DESCRIPTION, ROOT


def _load():
    file = ROOT / ".cache/native/x1_core.so"
    if not file.exists():
        raise ImportError("缺少 x1_core，请先运行 native/build.sh")
    spec = spec_from_file_location("x1_core", file)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


core = _load()


@cache
def robot():
    """Meshes and chains of the X1, loaded once per process."""
    return core.Robot(str(DESCRIPTION))
