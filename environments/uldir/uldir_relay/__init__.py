"""Verifiers discovers the environment, taskset and harness by package name."""

from importlib import import_module

_modules = {"RelayEnv": ".env", "RelayTaskset": ".taskset", "UldirPrimeAgentHarness": ".harness"}
__all__ = list(_modules)


def __getattr__(name):
    if name not in _modules:
        raise AttributeError(name)
    value = getattr(import_module(_modules[name], __name__), name)
    globals()[name] = value
    return value
