"""Load private units so ROS-free substitutes never replace live ROS classes."""

from contextlib import contextmanager
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import ModuleType

import pytest


@contextmanager
def isolated_imports():
    root = Path(__file__).resolve().parents[3]
    with pytest.MonkeyPatch.context() as imports:
        for package in ("cyclo_data", "orchestrator", "shared"):
            imports.syspath_prepend(str(root / package))

        def stub(name, **attrs):
            module = ModuleType(name)
            vars(module).update(attrs)
            imports.setitem(sys.modules, name, module)

        def load(name):
            # A normal import would cache modules bound to the temporary types.
            path = (root / "cyclo_data").joinpath(*name.split(".")).with_suffix(".py")
            spec = spec_from_file_location(name, path)
            module = module_from_spec(spec)
            imports.setitem(sys.modules, name, module)
            spec.loader.exec_module(module)
            return module

        yield stub, load
