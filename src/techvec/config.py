"""
YAML config files -> frozen dataclasses.

    cfg = DataprepConfig.from_yaml("configs/dataprep/abc_ds_v3.yaml", overrides=["raster.variants=1"])

A config class is a frozen dataclass that derives from Config and checks its own values in __post_init__ (raise
ConfigError, e.g. through check()). Loading is strict:
  * every value is converted to the type of its field: YAML reads `1e-5` as a string and `[1, 2]` as a list, the
    field says float / tuple[float, float];
  * an unknown key is an error (with the closest known key as a hint), so a typo cannot be silently ignored;
  * a nested dataclass field is built from the nested mapping.

overrides: "section.key=value" strings (from `--set` on the command line); the value is parsed as YAML.

parse_args() is the command line of every config-driven command: CONFIG, the command's own arguments (what to
process, where to write), --set overrides. save_config() writes the settings of a run next to its results.
"""
from __future__ import annotations

import argparse
import dataclasses
import difflib
import shlex
import sys
import types
import typing
from pathlib import Path

import yaml


class ConfigError(ValueError):
    pass


def check(ok: bool, message: str):
    if not ok:
        raise ConfigError(message)


@dataclasses.dataclass(frozen=True)
class Config:
    @classmethod
    def from_yaml(cls, path, overrides=()):
        raw = yaml.safe_load(Path(path).read_text()) or {}
        return cls.from_dict(apply_overrides(raw, overrides))

    @classmethod
    def from_dict(cls, data: dict):
        return _build(cls, data, "")

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def to_yaml(self, header: str = "") -> str:
        """The config as YAML that from_yaml reads back; header: comment lines on top (e.g. the command)."""
        top = "".join(f"# {line}\n" for line in header.splitlines())
        return top + _dump(self.to_dict())


class _Dumper(yaml.SafeDumper):
    """Sections as blocks, lists of numbers on one line: [35, 95]."""


_Dumper.add_representer(list, lambda d, v: d.represent_sequence("tag:yaml.org,2002:seq", v, flow_style=True))


def _dump(v) -> str:
    return yaml.dump(_plain(v), Dumper=_Dumper, sort_keys=False, allow_unicode=True, default_flow_style=False)


def _plain(v):
    if isinstance(v, Config):
        v = v.to_dict()
    if isinstance(v, argparse.Namespace):
        v = vars(v)
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, Path):
        return str(v)
    return v


def parse_args(cls, description: str, add_arguments=None, argv=None):
    """CONFIG [own arguments] [--set key=value ...] -> (config of class cls, argparse namespace).
    add_arguments(parser) adds the command's own arguments. Config errors end with a usage message, no traceback."""
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="YAML config")
    if add_arguments is not None:
        add_arguments(ap)
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, e.g. --set fit.tol=2 (repeatable)")
    args = ap.parse_args(argv)
    try:
        cfg = cls.from_yaml(args.config, args.overrides)
    except (ConfigError, OSError) as e:
        ap.error(str(e))
    return cfg, args


def command_line() -> str:
    """The command as typed (techvec.cli puts "techvec <command>" into argv[0])."""
    return " ".join([sys.argv[0], shlex.join(sys.argv[1:])]).strip()


def save_config(folder, cfg, name: str = "config.yaml") -> Path:
    """The settings of a run -> <folder>/<name>: YAML with the command line as a comment on top. A Config is
    written so that from_yaml reads it back (the run can be repeated with it); a dict holds plain settings."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    if isinstance(cfg, Config):
        path.write_text(cfg.to_yaml(header=command_line()))
    else:
        path.write_text(f"# {command_line()}\n" + _dump(cfg))
    return path


def apply_overrides(raw: dict, overrides) -> dict:
    for item in overrides:
        key, sep, text = item.partition("=")
        if not sep or not key:
            raise ConfigError(f"override {item!r}: expected section.key=value")
        *parents, leaf = key.strip().split(".")
        node = raw
        for p in parents:
            node = node.setdefault(p, {})
            if not isinstance(node, dict):
                raise ConfigError(f"override {item!r}: {p} is not a section")
        node[leaf] = yaml.safe_load(text)
    return raw


def _build(cls, data, where):
    if not isinstance(data, dict):
        raise ConfigError(f"{where or 'config'}: expected a mapping, got {type(data).__name__}")
    fields = {f.name for f in dataclasses.fields(cls)}
    hints = typing.get_type_hints(cls)
    for key in data:
        if key not in fields:
            near = difflib.get_close_matches(str(key), fields, n=1)
            hint = f" (did you mean {near[0]}?)" if near else ""
            raise ConfigError(f"{where}{key}: unknown key{hint}")
    values = {k: _convert(hints[k], v, f"{where}{k}") for k, v in data.items()}
    missing = [f.name for f in dataclasses.fields(cls) if f.name not in values
               and f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING]
    if missing:
        raise ConfigError(f"{where or 'config'}: missing {', '.join(missing)}")
    try:
        return cls(**values)
    except ConfigError as e:
        raise ConfigError(f"{where.rstrip('.') or cls.__name__}: {e}") from None


def _convert(tp, value, where):
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if tp is typing.Any:
        return value
    if origin in (typing.Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        errors = []
        for a in args:
            if a is type(None):
                continue
            try:
                return _convert(a, value, where)
            except ConfigError as e:
                errors.append(str(e))
        raise ConfigError(errors[-1] if errors else f"{where}: unexpected value {value!r}")
    if origin is typing.Literal:
        if value not in args:
            raise ConfigError(f"{where}: {value!r} is not one of {', '.join(map(repr, args))}")
        return value
    if isinstance(tp, type) and dataclasses.is_dataclass(tp):
        return _build(tp, value, where + ".")
    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{where}: expected a list, got {value!r}")
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_convert(args[0], v, f"{where}[{i}]") for i, v in enumerate(value))
        if args and len(args) != len(value):
            raise ConfigError(f"{where}: expected {len(args)} values, got {len(value)}")
        return tuple(_convert(a, v, f"{where}[{i}]") for i, (a, v) in enumerate(zip(args, value)))
    if origin is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"{where}: expected a mapping, got {value!r}")
        kt, vt = args or (typing.Any, typing.Any)
        return {_convert(kt, k, f"{where}.{k}"): _convert(vt, v, f"{where}.{k}") for k, v in value.items()}
    if tp is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{where}: expected true / false, got {value!r}")
        return value
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, (int, str)):
            raise ConfigError(f"{where}: expected an integer, got {value!r}")
        try:
            return int(value)
        except ValueError:
            raise ConfigError(f"{where}: expected an integer, got {value!r}") from None
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise ConfigError(f"{where}: expected a number, got {value!r}")
        try:
            return float(value)
        except ValueError:
            raise ConfigError(f"{where}: expected a number, got {value!r}") from None
    if tp is str:
        if not isinstance(value, str):
            raise ConfigError(f"{where}: expected a string, got {value!r}")
        return value
    if tp is Path:
        if not isinstance(value, (str, Path)):
            raise ConfigError(f"{where}: expected a path, got {value!r}")
        return Path(value)
    raise ConfigError(f"{where}: unsupported field type {tp!r}")
