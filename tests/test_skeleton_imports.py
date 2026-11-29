"""Every T0 package module has a smoke import test."""

import importlib
import pkgutil

import elsa
import pytest


MODULES = ["elsa"] + sorted(module.name for module in pkgutil.walk_packages(elsa.__path__, "elsa."))


@pytest.mark.parametrize("module_name", MODULES)
def test_package_module_imports(module_name):
    assert importlib.import_module(module_name) is not None
