"""YAML configs with attribute access and dotted command-line overrides."""

from __future__ import annotations

import copy
from typing import Any, Iterable, Mapping

import yaml


def _wrap(value: Any) -> Any:
    if isinstance(value, Config):
        return value
    if isinstance(value, Mapping):
        return Config(value)
    if isinstance(value, list):
        return [_wrap(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_wrap(v) for v in value)
    return value


class Config(dict):
    """Nested dict with attribute access."""

    def __init__(self, *args, **kwargs):
        super().__init__()
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def __setitem__(self, key: str, value: Any) -> None:
        super().__setitem__(key, _wrap(value))

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def set_path(self, path: str, value: Any) -> None:
        parts = path.split(".")
        node = self
        for part in parts[:-1]:
            if part not in node or not isinstance(node[part], Config):
                node[part] = Config()
            node = node[part]
        node[parts[-1]] = value

    def copy(self) -> "Config":
        return Config(copy.deepcopy(dict(self)))

    def to_dict(self) -> dict:
        out = {}
        for key, value in self.items():
            if isinstance(value, Config):
                out[key] = value.to_dict()
            elif isinstance(value, list):
                out[key] = [v.to_dict() if isinstance(v, Config) else v for v in value]
            else:
                out[key] = value
        return out

    def save(self, path: str) -> None:
        with open(path, "w") as handle:
            handle.write(yaml.safe_dump(self.to_dict(), sort_keys=False))


def merge(base: Mapping, update: Mapping) -> Config:
    """Recursive dict merge; `update` wins on conflicts."""
    out = Config(base)
    for key, value in update.items():
        if key in out and isinstance(out[key], Mapping) and isinstance(value, Mapping):
            out[key] = merge(out[key], value)
        else:
            out[key] = value
    return out


def parse_override(item: str) -> tuple[str, Any]:
    if "=" not in item:
        raise ValueError(f"Override '{item}' is not of the form key.path=value")
    key, raw = item.split("=", 1)
    try:
        value = yaml.safe_load(raw)
    except yaml.YAMLError:
        value = raw
    return key.strip(), value


def load_config(path: str, overrides: Iterable[str] = ()) -> Config:
    """Load a YAML config and apply `key.path=value` overrides."""
    with open(path) as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"{path} does not contain a YAML mapping")
    cfg = Config(raw)
    for item in overrides:
        key, value = parse_override(item)
        cfg.set_path(key, value)
    return cfg
