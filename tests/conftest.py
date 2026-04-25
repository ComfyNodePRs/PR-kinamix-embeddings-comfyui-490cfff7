"""Pytest fixtures for kinamix-embeddings-comfyui tests.

The package directory uses dashes in its name (kinamix-embeddings-comfyui-public)
which ComfyUI's custom-node loader handles via spec_from_file_location, but
which Python's standard import machinery can't load directly. We replicate
ComfyUI's loader here under an underscored alias so tests can import the
node module without a running ComfyUI install.
"""

import importlib.util
import sys
import types
from pathlib import Path


def _install_folder_paths_stub():
    if "folder_paths" in sys.modules:
        return
    stub = types.ModuleType("folder_paths")
    stub.get_filename_list = lambda key: []
    stub.get_full_path = lambda key, name: name
    stub.add_model_folder_path = lambda key, path: None
    sys.modules["folder_paths"] = stub


def _load_package_as(pkg_name: str, pkg_root: Path):
    if pkg_name in sys.modules:
        return
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        str(pkg_root / "__init__.py"),
        submodule_search_locations=[str(pkg_root)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = module
    spec.loader.exec_module(module)


_install_folder_paths_stub()
_load_package_as(
    "kinamix_embeddings_comfyui",
    Path(__file__).resolve().parent.parent,
)
