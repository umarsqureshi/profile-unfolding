"""Method registry. A method's config is `method_defaults[<family>]` updated
by `methods[<key>]`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Type

from profile_unfolding.config import Config, merge
from profile_unfolding.methods.aussie import AussieMethod
from profile_unfolding.methods.base import Method, MethodResult, RunContext
from profile_unfolding.methods.omnifold import OmniFoldMethod
from profile_unfolding.methods.ran import RANMethod


@dataclass
class MethodSpec:
    key: str
    label: str
    cls: Type[Method]
    family: str
    profile: bool
    color: str


METHODS: dict[str, MethodSpec] = {spec.key: spec for spec in (
    MethodSpec("ran", "RAN", RANMethod, "ran", False, "tab:blue"),
    MethodSpec("profile_ran", "Profile RAN", RANMethod, "ran", True, "tab:red"),
    MethodSpec("omnifold", "OmniFold", OmniFoldMethod, "omnifold", False, "tab:green"),
    MethodSpec("profile_omnifold", "Profile OmniFold", OmniFoldMethod, "omnifold",
               True, "tab:purple"),
    MethodSpec("aussie", "Aussie", AussieMethod, "aussie", False, "tab:cyan"),
    MethodSpec("profile_aussie", "Profile Aussie", AussieMethod, "aussie", True, "teal"),
)}


def method_config(key: str, cfg: Config) -> Config:
    spec = METHODS[key]
    resolved = Config(cfg.get("method_defaults", {}).get(spec.family, {})).copy()
    return merge(resolved, cfg.get("methods", {}).get(key, {}) or {})


def build_method(key: str, cfg: Config) -> Method:
    if key not in METHODS:
        raise KeyError(f"Unknown method '{key}'. Available: {sorted(METHODS)}")
    spec = METHODS[key]
    return spec.cls(method_config(key, cfg), key=spec.key, label=spec.label,
                    profile=spec.profile)


__all__ = ["METHODS", "Method", "MethodResult", "RunContext", "build_method",
           "method_config"]
