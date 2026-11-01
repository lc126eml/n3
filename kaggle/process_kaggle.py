import argparse
import ast
import json
import os
import pprint
import random
import re
import subprocess
import sys
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import yaml
from ruamel.yaml import YAML as _RuamelYAML
from lock_utils import file_lock


BASE_DIR = Path(__file__).resolve().parent
_ROUNDTRIP_YAML = _RuamelYAML()
_ROUNDTRIP_YAML.preserve_quotes = True
_ROUNDTRIP_YAML.width = 4096
_LAUNCH_OVERRIDE_BEGIN = "# BEGIN_KAGGLE_RUNTIME_OVERRIDES"
_LAUNCH_OVERRIDE_END = "# END_KAGGLE_RUNTIME_OVERRIDES"
_DEFAULT_N3_GITHUB_ZIP_URL = "https://github.com/lc126eml/n3/archive/refs/heads/master.zip"


def _load_yaml(path: Path):
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _write_yaml(path: Path, data) -> None:
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def _parse_time(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value)
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            return None
    return None


def _apply_end_time_runtime_override(cfg: dict, *, now=None, max_hours: float = 11.5) -> float | None:
    """Set simple.total_run_time_hr to the time remaining until cfg.end_time."""
    end_time = cfg.get("end_time")
    if end_time in (None, ""):
        return None

    if now is None:
        now = datetime.now()

    if isinstance(end_time, bool) or not isinstance(end_time, (int, float)):
        return None

    end_time_hr = float(end_time)
    if not 0 <= end_time_hr < 24:
        return None

    now_hr = now.hour + now.minute / 60.0
    total_run_time_hr = min(max_hours, end_time_hr - now_hr)
    if total_run_time_hr < 3:
        return None
    simple = cfg.setdefault("simple", [])
    if not isinstance(simple, list):
        return None

    replaced = False
    for item in simple:
        if isinstance(item, dict) and "total_run_time_hr" in item:
            item["total_run_time_hr"] = total_run_time_hr
            replaced = True
    if not replaced:
        simple.insert(0, {"total_run_time_hr": total_run_time_hr})
    return total_run_time_hr


def _effective_left_time_for_selection(left_time, notebooks, default_left_time=30.0, now=None):
    if now is None:
        now = datetime.now()
    if left_time is None:
        left_time = default_left_time
    left_time = float(left_time or 0)
    for notebook in notebooks or []:
        start_time = _parse_time(notebook.get("start_time"))
        if start_time is None:
            continue
        elapsed_hr = (now - start_time).total_seconds() / 3600.0
        if elapsed_hr > 0:
            left_time -= elapsed_hr
    return left_time


def _load_yaml_roundtrip(path: Path):
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return _ROUNDTRIP_YAML.load(f) or {}


def _write_yaml_roundtrip(path: Path, data) -> None:
    with path.open("w", encoding="utf-8") as f:
        _ROUNDTRIP_YAML.dump(data, f)


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _unique_extend(target, values):
    for item in values:
        if item not in target:
            target.append(item)


def _bool_str(v: bool) -> str:
    return "true" if bool(v) else "false"


def _get_source_name(value) -> str | None:
    sources = _as_list(value)
    if not sources:
        return None
    src = sources[0]
    if not isinstance(src, str):
        src = str(src)
    src = src.strip()
    if not src:
        return None
    if "/" in src:
        return src.split("/", 1)[1]
    return src


def _kernel_checkpoint_path(kernel_id: str) -> str | None:
    text = str(kernel_id or "").strip()
    if "/" not in text:
        return None
    owner, slug = text.split("/", 1)
    owner = owner.strip()
    slug = slug.strip()
    if not owner or not slug:
        return None
    return f"/kaggle/input/notebooks/{owner}/{slug}/logs/ckpts/checkpoint.pt"


def _dataset_checkpoint_path(dataset_id: str) -> str | None:
    text = str(dataset_id or "").strip()
    if not text:
        return None
    owner, slug = text.split("/", 1)
    owner = owner.strip()
    slug = slug.strip()
    if not owner or not slug:
        return None
    return f"/kaggle/input/datasets/{owner}/{slug}/logs/ckpts/checkpoint.pt"


def _effective_resume_checkpoint_path(cfg: dict):
    resume_checkpoint_path = cfg.get("resume_checkpoint_path")
    if resume_checkpoint_path is not None:
        return str(resume_checkpoint_path)
    if not cfg.get("resume_full_ckpt"):
        return None
    resume_source = cfg.get("resume_source")
    if resume_source == "kernel":
        sources = _as_list(cfg.get("kernel_sources"))
        return _kernel_checkpoint_path(sources[0]) if sources else None
    if resume_source == "dataset":
        sources = _as_list(cfg.get("dataset_sources"))
        return _dataset_checkpoint_path(sources[0]) if sources else None
    return None


def _load_token(owner_id: str):
    tokens = _load_yaml(BASE_DIR / "tokens.yaml")
    if isinstance(tokens, dict):
        if owner_id in tokens:
            return tokens[owner_id]
        for item in _as_list(tokens.get("tokens")):
            if isinstance(item, dict) and owner_id in item:
                return item[owner_id]
    if isinstance(tokens, list):
        for item in tokens:
            if isinstance(item, dict) and owner_id in item:
                return item[owner_id]
    return None


def _slugify(text: str) -> str:
    out = []
    prev_dash = False
    for ch in str(text).lower():
        if ch.isalnum():
            out.append(ch)
            prev_dash = False
        elif not prev_dash:
            out.append("-")
            prev_dash = True
    slug = "".join(out).strip("-")
    return slug or "n3r"


def _abbr_token(text: str) -> str:
    parts = re.split(r"[_-]+", str(text))
    if len(parts) >= 1:
        return "".join(p[:1] for p in parts if p)
    return re.sub(r"[^A-Za-z0-9]+", "", str(text))


def _abbr_value(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "T" if value else "F"
    if isinstance(value, int):
        return str(value).strip("-")
    if isinstance(value, float):
        return f"{value}".replace(".", "").replace("+", "")
    text = str(value)
    if re.search(r"[_-]+", text):
        text = _abbr_token(text)
    return re.sub(r"[^A-Za-z0-9]+", "", text)


def _derived_slug(cfg: dict) -> str:
    parts = []
    desc_heads = cfg.get("desc", "") + ''.join(random.choices('0123456789', k=3))
    parts.append(str(desc_heads))
    desc = None
    desc_keys = _as_list(cfg.get("desc_keys"))
    if desc_keys:
        simple_updates = {k: v for k, v in _iter_simple_updates(cfg)}
        desc_parts = []
        for key in desc_keys:
            value = simple_updates.get(key, cfg.get(key))
            if value is None:
                continue
            key_str = _abbr_token(key)
            value_str = _abbr_value(value)
            if not value_str:
                continue
            desc_parts.append(f"{key_str}{value_str}")
        if desc_parts:
            desc = "-".join(desc_parts)
    if desc not in (None, ""):
        parts.append(str(desc))
    if cfg.get("run_id") not in (None, ""):
        parts.append(f"r{cfg['run_id']}")
    # if cfg.get("seed") not in (None, ""):
    #     parts.append(str(cfg["seed"]))
    return _slugify("-".join(parts))


def _build_memo(cfg: dict) -> str:
    parts = []
    memo = cfg.get("memo")
    if memo not in (None, ""):
        parts.append(str(memo))

    simple_updates = {k: v for k, v in _iter_simple_updates(cfg)}
    for key in _as_list(cfg.get("memo_keys")):
        value = simple_updates.get(key, cfg.get(key))
        if value is None:
            continue
        parts.append(f"{key}:{value}")

    return "; ".join(parts)


def _build_kernel_id(cfg: dict) -> str:
    owner = cfg["id"]
    slug = str(cfg.get("slug") or _derived_slug(cfg)).strip()
    if not slug:
        raise ValueError("config.yaml requires non-empty 'slug'")
    return f"{owner}/{slug}"


def _launch_script_name(cfg: dict | None = None) -> str:
    if cfg is not None and bool(cfg.get("enable_tpu", False)):
        return "launch_kaggle_tpu.py"
    return "launch_kaggle.py"


def _launch_code_file(cfg: dict | None = None) -> str:
    return f"../training/{_launch_script_name(cfg)}"


def _update_metadata(cfg: dict, *, write: bool = True) -> dict:
    meta_path = BASE_DIR / "kernel-metadata.json"
    meta = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    meta["id"] = _build_kernel_id(cfg)
    meta["title"] = str(cfg.get("title") or meta["id"].split("/", 1)[1].replace("-", " "))
    meta["code_file"] = _launch_code_file(cfg)
    meta["language"] = "python"
    meta["kernel_type"] = "script"
    enable_tpu = bool(cfg.get("enable_tpu", False))
    enable_gpu_cfg = cfg.get("enable_gpu")
    enable_gpu = bool(enable_gpu_cfg) if enable_gpu_cfg is not None else (not enable_tpu)
    meta["is_private"] = _bool_str(cfg.get("is_private", True))
    meta["enable_gpu"] = _bool_str(enable_gpu)
    meta["enable_tpu"] = _bool_str(enable_tpu)
    meta["enable_internet"] = _bool_str(cfg.get("enable_internet", True))
    dataset_sources = []
    _unique_extend(
        dataset_sources,
        [
            "liucong12601/timm-repos",
            "sinayliu/dino-ds",
            "sinayliu/vomega-ds",
            "liucong12601/hsm-train-part01",
            "liucong12601/hsm-train-part02",
            "liucong12601/hsm-train-part03",
            "liucong12601/hsm-train-part04",
            "liucong12601/hsm-train-part05",
            "liucong12601/hsm-test-val",
            "liucong12601/depth-file-list2",
            "sinayliu/temp-db",
            "sinayliu/scnt-p02",
            "sinayliu/scnt-p03",
            "sinayliu/scnt-p04",
            "sinayliu/scnt-p05",
            "sinayliu/scnt-p06",
            "sinayliu/scnt-p07",
            "sinayliu/scnt-p08",
            "sinayliu/scnt-p09",
            "sinayliu/scnt-p10",
            "sinayliu/scnt-p11",
            "sinayliu/scnt-p12",
            "qqmail4092/bmvs-01",
            "qqmail4092/bmvs-02",
            "qqmail4092/bmvsp-01",
            "qqmail4092/bmvsp-02",
            "qqmail4092/bmvsp-03",
            "qqmail4092/bmvsp-04",
            "qqmail4092/bmvsp-05",
            "qqmail4092/bmvspp-01",
            "qqmail4092/bmvspp-02",
            "qqmail4092/bmvspp-03",
            "qqmail4092/bmvspp-04",
        ],
    )
    _unique_extend(dataset_sources, [str(x) for x in _as_list(cfg.get("dataset_sources"))])
    meta["dataset_sources"] = dataset_sources
    meta["competition_sources"] = [str(x) for x in _as_list(cfg.get("competition_sources"))]
    meta["kernel_sources"] = [str(x) for x in _as_list(cfg.get("kernel_sources"))]
    meta["model_sources"] = [str(x) for x in _as_list(cfg.get("model_sources"))]

    if write:
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _resolve_resume_source(cfg: dict):
    if not cfg.get("resume_full_ckpt"):
        return None
    resume_source = cfg.get("resume_source")
    if resume_source == "kernel":
        sources = _as_list(cfg.get("kernel_sources"))
    elif resume_source == "dataset":
        sources = _as_list(cfg.get("dataset_sources"))
    else:
        return None
    return str(sources[0]) if sources else None


def _resume_skip_keys(cfg: dict) -> list[str]:
    for key, value in _iter_simple_updates(cfg):
        if key == "checkpoint.resume_config_skip_keys":
            return [str(x) for x in _as_list(value) if str(x)]
    return []


def _resume_allows_yaml_override(dot_path: str, skip_keys: list[str]) -> bool:
    path = str(dot_path)
    for skip in skip_keys:
        if path == skip or path.startswith(skip + "."):
            return True
    return False


def _infer_from_source_id(source_id: str) -> tuple[str | None, int, str]:
    if not source_id or not isinstance(source_id, str):
        raise ValueError("resume_infer requires a valid source id string.")
    source_id = source_id.strip()
    match = re.fullmatch(r"(?:(?P<prefix>.+)-)?r(?P<run_id>\d+)(?P<suffix>-[^-]+)?", source_id)
    if not match:
        raise ValueError(f"Unsupported source id format for n3r resume_infer: {source_id}")
    prefix = match.group("prefix")
    run_id = int(match.group("run_id"))
    suffix = match.group("suffix") or ""
    return prefix, run_id, suffix


def _apply_resume_infer(cfg: dict) -> dict | None:
    if not (cfg.get("resume_full_ckpt") and cfg.get("resume_infer")):
        return None
    resume_source = cfg.get("resume_source")
    if resume_source == "kernel":
        source_name = _get_source_name(cfg.get("kernel_sources"))
    elif resume_source == "dataset":
        source_name = _get_source_name(cfg.get("dataset_sources"))
    else:
        raise ValueError(f"Unsupported resume_source for resume_infer: {resume_source}")

    prefix, inferred_run_id, suffix = _infer_from_source_id(source_name)
    explicit_run_id = cfg.get("run_id")
    if explicit_run_id in (None, ""):
        next_run_id = int(inferred_run_id) + 1
    else:
        next_run_id = int(explicit_run_id)
    cfg["run_id"] = next_run_id
    cfg["slug"] = (f"{prefix}-" if prefix else "") + f"r{next_run_id}{suffix}"
    return {
        "source": source_name,
        "inferred_run_id": inferred_run_id,
        "applied_run_id": next_run_id,
        "slug": cfg["slug"],
    }


def _iter_simple_updates(cfg: dict):
    simple = cfg.get("simple")
    if simple is None:
        return []
    updates = []
    def flatten_nested_dict(nested_dict, parent_key="", sep="."):
        """
        Recursively flatten a nested dictionary into full key-value pairs.
        
        Args:
            nested_dict: The nested dictionary to flatten (supports any depth)
            parent_key: Internal use (tracks the parent key path)
            sep: Separator for joining keys (default: dot ".")
        
        Returns:
            dict: Flattened dict with full hierarchical keys
        """
        items = []
        for key, value in nested_dict.items():
            # Build the full key path (e.g., "postprocess.train" + "." + "align.to_first_cam")
            full_key = f"{parent_key}{sep}{key}" if parent_key else key
            
            # If the value is a dict (nested level), recurse
            if isinstance(value, dict):
                # Recursively process the nested dict and extend the items list
                items.extend(flatten_nested_dict(value, full_key, sep=sep).items())
            else:
                # If it's a final value (bool/int/str), add to items
                items.append((full_key, value))
        
        # Convert the list of (key, value) tuples to a dict
        return dict(items)
    for item in simple:
        if not isinstance(item, dict):
            continue
        # item = _expand(item)
        item = flatten_nested_dict(item)
        for prefix, val in item.items():
            # print(f"collect {prefix} {val}")
            updates.append((prefix, val))
    return updates


def _runtime_override_alias_map() -> dict[str, str]:
    return {
        "lr": "optim.options.lr.0.scheduler.schedulers.0.end_value",
    }


def _build_runtime_config_name(cfg: dict) -> str | None:
    value = cfg.get("config_name")
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _build_runtime_config_overrides(cfg: dict, *, kernel_id: str | None = None) -> dict[str, object]:
    updates = []
    aliases = _runtime_override_alias_map()
    for key, value in _iter_simple_updates(cfg):
        updates.append((aliases.get(key, key), value))

    if cfg.get("resume_full_ckpt"):
        skip_keys = _resume_skip_keys(cfg)
        updates = [
            (k, v)
            for k, v in updates
            if k == "checkpoint.resume_config_skip_keys" or _resume_allows_yaml_override(k, skip_keys)
        ]

    out: dict[str, object] = {}
    for key, value in updates:
        if key in out:
            del out[key]
        out[str(key)] = value

    resume_checkpoint_path = _effective_resume_checkpoint_path(cfg)
    out["checkpoint.resume_checkpoint_path"] = resume_checkpoint_path
    out["kernel_id"] = kernel_id if kernel_id is not None else _build_kernel_id(cfg)
    if cfg.get("seed") is not None and (
        not cfg.get("resume_full_ckpt") or _resume_allows_yaml_override("seed_value", _resume_skip_keys(cfg))
    ):
        out["seed_value"] = cfg.get("seed")
    elif "seed_value" in out:
        del out["seed_value"]

    return out


def _launch_py_path(cfg: dict | None = None) -> Path:
    return (BASE_DIR.parent / "training" / _launch_script_name(cfg)).resolve()


def _training_config_path(config_name: str) -> Path:
    return (BASE_DIR.parent / "training" / "configs" / Path(*str(config_name).split("/"))).with_suffix(".yaml").resolve()


def _training_config_value(config_name: str, key: str):
    path = _training_config_path(config_name)
    data = _load_yaml_roundtrip(path)
    if not isinstance(data, dict):
        return None
    return data.get(key)


def _resolve_n3_github_zip_url(cfg: dict) -> str:
    value = cfg.get("n3_github_zip_url")
    if value in (None, ""):
        config_name = _build_runtime_config_name(cfg) or "default_kaggle"
        value = _training_config_value(config_name, "n3_github_zip_url")
    if value in (None, ""):
        value = _training_config_value("default_kaggle", "n3_github_zip_url")
    if value in (None, ""):
        value = _DEFAULT_N3_GITHUB_ZIP_URL
    return str(value).strip() or _DEFAULT_N3_GITHUB_ZIP_URL


def _git_branch_from_n3_github_zip_url(url: object) -> str | None:
    text = str(url or "").strip()
    if not text:
        return None
    text = text.split("?", 1)[0].rstrip("/")
    filename = text.rsplit("/", 1)[-1].strip()
    if filename.endswith(".zip"):
        filename = filename[:-4]
    return filename or None


def _apply_n3_github_zip_url_to_launch_py(
    cfg: dict,
    *,
    write: bool = True,
) -> tuple[Path, list[tuple[str, object, object]]] | None:
    path = _launch_py_path(cfg)
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(
        r'''(?m)^(_N3_GITHUB_ZIP_URL\s*=\s*)((?:"[^"]*"|'[^']*'))\s*$'''
    )
    match = pattern.search(text)
    if not match:
        raise ValueError(f"_N3_GITHUB_ZIP_URL assignment not found in {path}")

    old_url = ast.literal_eval(match.group(2))
    new_url = _resolve_n3_github_zip_url(cfg)
    if old_url == new_url:
        return None

    replacement = f"{match.group(1)}{new_url!r}"
    if write:
        path.write_text(pattern.sub(replacement, text, count=1), encoding="utf-8")
    return path, [("n3_github_zip_url", old_url, new_url)]


def _load_launch_runtime_overrides(
    launch_py_path: Path | None = None,
) -> tuple[Path, str | None, dict[str, object], str]:
    path = launch_py_path or _launch_py_path()
    text = path.read_text(encoding="utf-8")
    block_re = re.compile(
        rf"(?s)({re.escape(_LAUNCH_OVERRIDE_BEGIN)}\n)(.*?)({re.escape(_LAUNCH_OVERRIDE_END)})"
    )
    m = block_re.search(text)
    if not m:
        raise ValueError(f"Managed override block not found in {path}")
    body = m.group(2)
    config_name_re = re.compile(r"(?m)^\s*KAGGLE_RUNTIME_CONFIG_NAME\s*=\s*(.+)\s*$")
    config_name_match = config_name_re.search(body)
    if not config_name_match:
        raise ValueError(f"KAGGLE_RUNTIME_CONFIG_NAME assignment not found in managed block: {path}")
    config_name_rhs = config_name_match.group(1).strip()
    try:
        config_name = ast.literal_eval(config_name_rhs)
    except Exception as exc:
        raise ValueError(f"Failed to parse KAGGLE_RUNTIME_CONFIG_NAME in {path}: {exc}") from exc
    if config_name is not None and not isinstance(config_name, str):
        raise ValueError(f"KAGGLE_RUNTIME_CONFIG_NAME must be a string or None in {path}")

    assign_re = re.compile(r"(?s)\bKAGGLE_RUNTIME_CONFIG_OVERRIDES\s*=\s*(.+)\Z")
    am = assign_re.search(body.strip())
    if not am:
        raise ValueError(f"KAGGLE_RUNTIME_CONFIG_OVERRIDES assignment not found in managed block: {path}")
    rhs = am.group(1).strip()
    try:
        data = ast.literal_eval(rhs)
    except Exception as exc:
        raise ValueError(f"Failed to parse KAGGLE_RUNTIME_CONFIG_OVERRIDES in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"KAGGLE_RUNTIME_CONFIG_OVERRIDES must be a dict in {path}")
    return path, config_name, data, text


def _apply_runtime_overrides_to_launch_py(
    cfg: dict,
    *,
    write: bool = True,
    kernel_id: str | None = None,
) -> list[tuple[Path, list[tuple[str, object, object]]]] | None:
    path, old_config_name, old_overrides, text = _load_launch_runtime_overrides(_launch_py_path(cfg))
    new_config_name = _build_runtime_config_name(cfg)
    new_overrides = _build_runtime_config_overrides(cfg, kernel_id=kernel_id)

    all_keys = []
    seen = set()
    if old_config_name != new_config_name:
        all_keys.append("config_name")
    for key in [*old_overrides.keys(), *new_overrides.keys()]:
        if key in seen:
            continue
        seen.add(key)
        all_keys.append(key)
    changes: list[tuple[str, object, object]] = []
    _missing = object()
    for key in all_keys:
        if key == "config_name":
            changes.append((key, old_config_name, new_config_name))
            continue
        old_value = old_overrides.get(key, _missing)
        new_value = new_overrides.get(key, _missing)
        if old_value is _missing and new_value is _missing:
            continue
        if old_value == new_value:
            changes.append((key, old_value, new_value))
            continue
        changes.append((key, old_value, new_value))

    if write and (old_config_name != new_config_name or old_overrides != new_overrides):
        block_re = re.compile(
            rf"(?s)({re.escape(_LAUNCH_OVERRIDE_BEGIN)}\n)(.*?)({re.escape(_LAUNCH_OVERRIDE_END)})"
        )
        rendered_config_name = pprint.pformat(new_config_name, width=120, sort_dicts=True)
        rendered = pprint.pformat(new_overrides, width=120, sort_dicts=True)
        def _repl(m):
            return (
                f"{m.group(1)}"
                f"KAGGLE_RUNTIME_CONFIG_NAME = {rendered_config_name}\n"
                f"KAGGLE_RUNTIME_CONFIG_OVERRIDES = {rendered}\n"
                f"{m.group(3)}"
            )

        text = block_re.sub(_repl, text, count=1)
        path.write_text(text, encoding="utf-8")

    if not changes:
        return None
    return [(path, changes)]


def _format_change_value(value) -> str:
    if isinstance(value, object) and type(value) is object:
        return "<missing>"
    return repr(value)


def _set_by_dot_path(data, dot_path: str, value) -> None:
    parts = [p for p in str(dot_path).split(".") if p]
    if not parts:
        raise ValueError(f"Invalid simple key: {dot_path!r}")

    cur = data
    for i, part in enumerate(parts):
        is_last = i == len(parts) - 1
        if isinstance(cur, list):
            if not part.isdigit():
                raise ValueError(f"Expected list index at '{'.'.join(parts[:i+1])}'")
            idx = int(part)
            if idx < 0 or idx >= len(cur):
                raise ValueError(f"List index out of range at '{'.'.join(parts[:i+1])}'")
            if is_last:
                cur[idx] = value
            else:
                cur = cur[idx]
            continue

        if not isinstance(cur, dict):
            raise ValueError(f"Cannot descend into non-container at '{'.'.join(parts[:i])}'")
        if part not in cur:
            raise ValueError(f"Key not found in yaml: '{'.'.join(parts[:i+1])}'")
        if is_last:
            cur[part] = value
        else:
            cur = cur[part]


def _get_by_dot_path(data, dot_path: str):
    parts = [p for p in str(dot_path).split(".") if p]
    if not parts:
        raise ValueError(f"Invalid simple key: {dot_path!r}")

    cur = data
    for i, part in enumerate(parts):
        if isinstance(cur, list):
            if not part.isdigit():
                raise ValueError(f"Expected list index at '{'.'.join(parts[:i+1])}'")
            idx = int(part)
            if idx < 0 or idx >= len(cur):
                raise ValueError(f"List index out of range at '{'.'.join(parts[:i+1])}'")
            cur = cur[idx]
            continue
        if not isinstance(cur, dict):
            raise ValueError(f"Cannot descend into non-container at '{'.'.join(parts[:i])}'")
        if part not in cur:
            raise ValueError(f"Key not found in yaml: '{'.'.join(parts[:i+1])}'")
        cur = cur[part]
    return cur


def _resolve_default_group_yaml(default_cfg: dict, group_name: str) -> Path | None:
    defaults = default_cfg.get("defaults")
    if not isinstance(defaults, list):
        return None

    selected = None
    for item in defaults:
        if isinstance(item, dict) and group_name in item:
            selected = item[group_name]
            break
    if selected in (None, ""):
        return None

    rel = Path(*str(selected).split("/")).with_suffix(".yaml")
    return (BASE_DIR.parent / "training" / "configs" / group_name / rel).resolve()


def _apply_simple_to_default_yaml(cfg: dict, *, write: bool = True) -> list[tuple[Path, list[tuple[str, object, object]]]] | None:
    updates = _iter_simple_updates(cfg)
    if not updates:
        return None
    # Keep shorthand keys in kaggle/config.yaml, but route them to the trainer yaml path.
    simple_key_aliases = {
        "lr": "optim.options.lr.0.scheduler.schedulers.0.end_value",
    }
    updates = [(simple_key_aliases.get(k, k), v) for k, v in updates]
    if cfg.get("resume_full_ckpt"):
        skip_keys = _resume_skip_keys(cfg)
        updates = [
            (k, v)
            for k, v in updates
            if k == "checkpoint.resume_config_skip_keys" or _resume_allows_yaml_override(k, skip_keys)
        ]
        if not updates:
            return None

    default_yaml_path = (BASE_DIR.parent / "training" / "configs" / "default.yaml").resolve()
    default_data = _load_yaml_roundtrip(default_yaml_path)
    if not isinstance(default_data, dict) or not default_data:
        raise ValueError(f"Failed to load default.yaml: {default_yaml_path}")

    routed_updates: dict[Path, list[tuple[str, object]]] = {}
    default_updates: list[tuple[str, object]] = []

    for key, value in updates:
        top_key, sep, remainder = str(key).partition(".")
        group_yaml = _resolve_default_group_yaml(default_data, top_key)
        if group_yaml is not None and remainder:
            routed_updates.setdefault(group_yaml, []).append((remainder, value))
            continue

        if top_key in default_data:
            default_updates.append((key, value))
            continue

        if group_yaml is None:
            raise ValueError(
                f"simple key '{key}' not found in default.yaml and no Hydra defaults group entry for '{top_key}'"
            )
        if not remainder:
            raise ValueError(f"simple key '{key}' must include a nested path inside group '{top_key}'")
        routed_updates.setdefault(group_yaml, []).append((remainder, value))

    results: list[tuple[Path, list[tuple[str, object, object]]]] = []

    if default_updates:
        default_change_rows: list[tuple[str, object, object]] = []
        for key, value in default_updates:
            old_value = _get_by_dot_path(default_data, key)
            _set_by_dot_path(default_data, key, value)
            default_change_rows.append((key, old_value, value))
        if write:
            _write_yaml_roundtrip(default_yaml_path, default_data)
        results.append((default_yaml_path, default_change_rows))

    for yaml_path, path_updates in routed_updates.items():
        group_data = _load_yaml_roundtrip(yaml_path)
        if not isinstance(group_data, dict) or not group_data:
            raise ValueError(f"Failed to load group config yaml: {yaml_path}")
        group_change_rows: list[tuple[str, object, object]] = []
        for key, value in path_updates:
            old_value = _get_by_dot_path(group_data, key)
            _set_by_dot_path(group_data, key, value)
            group_change_rows.append((key, old_value, value))
        if write:
            _write_yaml_roundtrip(yaml_path, group_data)
        results.append((yaml_path, group_change_rows))

    return results


def _apply_special_to_default_yaml(cfg: dict, *, write: bool = True) -> list[tuple[Path, list[tuple[str, object, object]]]] | None:
    updates: list[tuple[str, object]] = []
    resume_checkpoint_path = _effective_resume_checkpoint_path(cfg)
    updates.append(
        (
            "checkpoint.resume_checkpoint_path",
            resume_checkpoint_path,
        )
    )
    if cfg.get("seed") is not None and (
        not cfg.get("resume_full_ckpt") or _resume_allows_yaml_override("seed_value", _resume_skip_keys(cfg))
    ):
        updates.append(("seed_value", cfg.get("seed")))
    if not updates:
        return None

    default_yaml_path = (BASE_DIR.parent / "training" / "configs" / "default.yaml").resolve()
    default_data = _load_yaml_roundtrip(default_yaml_path)
    if not isinstance(default_data, dict) or not default_data:
        raise ValueError(f"Failed to load default.yaml: {default_yaml_path}")
    change_rows: list[tuple[str, object, object]] = []
    for key, value in updates:
        old_value = _get_by_dot_path(default_data, key)
        _set_by_dot_path(default_data, key, value)
        change_rows.append((key, old_value, value))
    if write:
        _write_yaml_roundtrip(default_yaml_path, default_data)
    return [(default_yaml_path, change_rows)]


def _add_running_node(
    cfg: dict,
    kernel_id: str,
    total_runs: int,
    config_kernel_path: Path,
    use_lock: bool = True,
    consume_available: bool = False,
) -> None:
    lock_ctx = file_lock(config_kernel_path, timeout_sec=600, poll_interval=3.0) if use_lock else nullcontext()
    with lock_ctx:
        kcfg = _load_yaml(config_kernel_path)
        running_nodes = kcfg.get("running_nodes") or []
        available_ids = kcfg.get("available_ids") or []
        owner_id = str(cfg["id"])
        default_quota_hours = _default_quota_hours_for_add_node(cfg, config_kernel_path)

        if consume_available and owner_id in available_ids:
            available_ids.remove(owner_id)
            kcfg["available_ids"] = available_ids

        node = None
        for item in running_nodes:
            if item.get("id") == owner_id:
                node = item
                break
        if node is None:
            node = {
                "id": owner_id,
                "left_time": float(kcfg.get("default_quota_hours", default_quota_hours) or default_quota_hours),
                "notebooks": [],
            }
            running_nodes.append(node)

        notebooks = node.get("notebooks") or []
        if any(nb.get("kernel_id") == kernel_id for nb in notebooks):
            return

        notebook = {
            "kernel_id": kernel_id,
            "memo": _build_memo(cfg),
            "run_id": int(cfg.get("run_id") or 0),
            "total_runs": int(total_runs),
            "start_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "resumed_from": _resolve_resume_source(cfg),
            "history_ids": [],
            "git_branch": _git_branch_from_n3_github_zip_url(_resolve_n3_github_zip_url(cfg)),
        }
        notebooks.append(notebook)
        node["notebooks"] = notebooks
        kcfg["running_nodes"] = running_nodes
        _write_yaml(config_kernel_path, kcfg)


def _is_tpu_add_node_config(cfg: dict, config_kernel_path: Path) -> bool:
    # Respect explicit TPU config, and fall back to TPU config filename convention.
    if bool(cfg.get("enable_tpu", False)):
        return True
    return "tpu" in config_kernel_path.name.lower()


def _default_total_runs_for_add_node(cfg: dict, config_kernel_path: Path) -> int:
    # Preserve legacy behavior: GPU add-node jobs default to 8 runs; TPU stays single-run unless configured.
    return 1 if _is_tpu_add_node_config(cfg, config_kernel_path) else 8


def _default_quota_hours_for_add_node(cfg: dict, config_kernel_path: Path) -> float:
    # Preserve legacy quota defaults when default_quota_hours is absent in queue config.
    return 20.0 if _is_tpu_add_node_config(cfg, config_kernel_path) else 30.0


def _choose_id_for_add_node(
    config_kernel_path: Path,
    *,
    notebook_limit: int = 2,
    default_quota_hours: float = 30.0,
    use_lock: bool = True,
) -> tuple[str, bool]:
    lock_ctx = file_lock(config_kernel_path, timeout_sec=600, poll_interval=3.0) if use_lock else nullcontext()
    with lock_ctx:
        kcfg = _load_yaml(config_kernel_path)
        running_nodes = kcfg.get("running_nodes") or []
        select_now = datetime.now()
        default_quota_hours = float(kcfg.get("default_quota_hours", default_quota_hours) or default_quota_hours)
        for node in running_nodes:
            if _effective_left_time_for_selection(
                node.get("left_time"),
                node.get("notebooks"),
                default_left_time=default_quota_hours,
                now=select_now,
            ) <= 0:
                continue
            notebooks = node.get("notebooks") or []
            if len(notebooks) >= notebook_limit:
                continue
            node_id = node.get("id")
            if node_id:
                return str(node_id), False

        available_ids = kcfg.get("available_ids") or []
        if not available_ids:
            raise ValueError("No available_ids left to assign.")
        return str(available_ids[0]), True


def main():
    parser = argparse.ArgumentParser(description="Prepare/push n3r Kaggle kernel")
    parser.add_argument("--cfg", default=str(BASE_DIR / "config.yaml"))
    parser.add_argument("--run", action="store_true", help="Run kaggle kernels push -p .")
    parser.add_argument("--concise", action="store_true", help="Minimal output")
    parser.add_argument("--push-output-only", action="store_true", help="Only output kaggle kernels push stdout/stderr.")
    parser.add_argument("--add-node", "--add-running-node", action="store_true", dest="add_running_node")
    parser.add_argument("--total-runs", type=int, default=None)
    parser.add_argument(
        "--config-kernel",
        default=None,
        help="Queue config path (default: TPU uses config_kernel_tpu.yaml, otherwise config_kernel.yaml).",
    )
    parser.add_argument("--no-lock", action="store_false", dest="lock", default=True, help="Disable config_kernel.yaml locking.")
    args = parser.parse_args()

    cfg_path = Path(args.cfg).expanduser()
    if not cfg_path.is_absolute():
        cfg_path = (BASE_DIR / cfg_path).resolve()
    cfg = _load_yaml(cfg_path)
    if not cfg:
        raise ValueError(f"Empty or missing config: {cfg_path}")
    _apply_end_time_runtime_override(cfg)
    resume_infer_info = _apply_resume_infer(cfg)
    if args.config_kernel:
        config_kernel_path = Path(args.config_kernel).expanduser()
        if not config_kernel_path.is_absolute():
            config_kernel_path = (BASE_DIR / config_kernel_path).resolve()
    else:
        config_kernel_name = "config_kernel_tpu.yaml" if bool(cfg.get("enable_tpu", False)) else "config_kernel.yaml"
        config_kernel_path = (BASE_DIR / config_kernel_name).resolve()

    selected_from_available = False
    if args.add_running_node and not cfg.get("id"):
        is_tpu_add = _is_tpu_add_node_config(cfg, config_kernel_path)
        notebook_limit = 1 if is_tpu_add else 2
        chosen_id, selected_from_available = _choose_id_for_add_node(
            config_kernel_path,
            notebook_limit=notebook_limit,
            default_quota_hours=(20.0 if is_tpu_add else 30.0),
            use_lock=args.lock,
        )
        cfg["id"] = chosen_id
    if "id" not in cfg or cfg.get("id") in (None, ""):
        raise ValueError("config.yaml requires 'id' (Kaggle owner id), or use --add-running-node with config_kernel.yaml.available_ids")

    write_files = bool(args.run)
    n3_github_zip_url_result = _apply_n3_github_zip_url_to_launch_py(cfg, write=write_files)
    meta = _update_metadata(cfg, write=write_files)
    runtime_override_result = _apply_runtime_overrides_to_launch_py(cfg, write=write_files, kernel_id=meta["id"])

    # Mirror pos behavior: this flag is an internal mode used by auto_resume.py.
    suppress_prep_output = bool(args.push_output_only)
    if not suppress_prep_output:
        if args.concise:
            print(f"kernel_id: {meta['id']}")
        else:
            if not write_files:
                print("Dry preview: no files modified (use --run to apply and push).")
            if resume_infer_info is not None:
                print(
                    "resume_infer: source=%s inferred_run_id=%s applied_run_id=%s slug=%s"
                    % (
                        resume_infer_info["source"],
                        resume_infer_info["inferred_run_id"],
                        resume_infer_info["applied_run_id"],
                        resume_infer_info["slug"],
                    )
                )
            print(f"{'Updated' if write_files else 'Would update'} {BASE_DIR / 'kernel-metadata.json'}")
            if n3_github_zip_url_result:
                launch_path, updates = n3_github_zip_url_result
                print(f"{'Updated' if write_files else 'Would update'} {launch_path}")
                for key, old_value, new_value in updates:
                    print(f"  {key}: {_format_change_value(old_value)} -> {_format_change_value(new_value)}")
            if runtime_override_result:
                for launch_path, updates in runtime_override_result:
                    print(f"{'Updated' if write_files else 'Would update'} {launch_path}")
                    print(f"runtime overrides: {[k for k, _, _ in updates]}")
                    for key, old_value, new_value in updates:
                        print(f"  {key}: {_format_change_value(old_value)} -> {_format_change_value(new_value)}")
            print(f"Kernel id: {meta['id']}")
            print(f"Title: {meta['title']}")
            print(f"Memo: {_build_memo(cfg)}")
            print(f"dataset_sources: {meta.get('dataset_sources', [])}")
            print(f"kernel_sources: {meta.get('kernel_sources', [])}")

    if not args.run:
        return

    owner_id = str(cfg["id"])
    token = _load_token(owner_id)
    if not token:
        raise ValueError(f"No Kaggle API token found for owner id '{owner_id}' in {BASE_DIR / 'tokens.yaml'}")

    env = os.environ.copy()
    env["KAGGLE_API_TOKEN"] = token
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = ["kaggle", "kernels", "push", "-p", "."]

    if args.push_output_only:
        result = subprocess.run(cmd, cwd=BASE_DIR, env=env, capture_output=True, text=True)
        if result.stdout:
            sys.stdout.write(result.stdout)
        if result.stderr:
            sys.stderr.write(result.stderr)
        if result.returncode != 0:
            raise SystemExit(result.returncode)
    else:
        subprocess.check_call(cmd, cwd=BASE_DIR, env=env)
    if args.add_running_node:
        cfg_total_runs = cfg.get("total_runs")
        if args.total_runs is not None:
            total_runs = args.total_runs
        elif cfg_total_runs not in (None, ""):
            total_runs = int(cfg_total_runs)
        else:
            total_runs = _default_total_runs_for_add_node(cfg, config_kernel_path)
        _add_running_node(
            cfg,
            meta["id"],
            total_runs,
            config_kernel_path,
            use_lock=args.lock,
            consume_available=selected_from_available,
        )


if __name__ == "__main__":
    main()
