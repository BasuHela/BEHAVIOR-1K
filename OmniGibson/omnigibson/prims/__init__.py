"""Legacy API. Importing one compatibility class must not construct the entire class hierarchy."""

from importlib import import_module

from omnigibson.usd.records import PRIM_CLASSES

_MODULES = {name: public for name, (public, _) in PRIM_CLASSES.items()}

__all__ = list(_MODULES)


def __getattr__(name):
    # These modules used to be imported as a side effect of loading USDObject.
    if name in _MODULES.values():
        return import_module(f"{__name__}.{name}")
    if name not in _MODULES:
        raise AttributeError(name)
    cls = getattr(import_module(f"{__name__}.{_MODULES[name]}"), name)
    globals()[name] = cls
    return cls
