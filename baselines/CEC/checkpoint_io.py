import os
import pickle
import shutil
import types
from typing import Any, Dict, Tuple

import jax
import orbax.checkpoint as ocp
from flax.training import orbax_utils


def _ensure_jax_tree_namespace() -> None:
    """Backfill jax.tree for older JAX versions (e.g., 0.4.18)."""
    if hasattr(jax, "tree"):
        return
    jax.tree = types.SimpleNamespace(  # type: ignore[attr-defined]
        map=jax.tree_util.tree_map,
        leaves=jax.tree_util.tree_leaves,
        flatten=jax.tree_util.tree_flatten,
        structure=jax.tree_util.tree_structure,
        unflatten=jax.tree_util.tree_unflatten,
    )


_ensure_jax_tree_namespace()


def normalize_ckpt_format(fmt: str) -> str:
    value = str(fmt).strip().lower()
    if value in ("pkl", "pickle"):
        return "pkl"
    if value in ("orbax", "orbax_pytree"):
        return "orbax"
    raise ValueError(f"Unsupported checkpoint format: {fmt}")


def build_checkpoint_paths(
    base_dir: str,
    fcp_prefix: str,
    seed: int,
    ckpt_id: int,
    suffix: str,
) -> Dict[str, str]:
    base_dir = os.path.abspath(base_dir)
    stem_name = f"{fcp_prefix}seed{int(seed)}_ckpt{int(ckpt_id)}{suffix}"
    stem = os.path.join(base_dir, stem_name)
    return {
        "stem": stem,
        "orbax_dir": stem,
        "legacy_pkl": f"{stem}.pkl",
    }


def checkpoint_exists(
    paths: Dict[str, str],
    ckpt_format: str,
    include_fallback: bool = True,
) -> bool:
    fmt = normalize_ckpt_format(ckpt_format)
    if fmt == "orbax":
        if os.path.isdir(paths["orbax_dir"]):
            return True
        return include_fallback and os.path.isfile(paths["legacy_pkl"])
    if os.path.isfile(paths["legacy_pkl"]):
        return True
    return include_fallback and os.path.isdir(paths["orbax_dir"])


def _save_orbax(checkpoint: Dict[str, Any], path: str, overwrite: bool = True) -> None:
    path = os.path.abspath(path)
    if os.path.exists(path):
        if not overwrite:
            raise FileExistsError(f"Checkpoint already exists: {path}")
        if os.path.isdir(path):
            shutil.rmtree(path)
        else:
            os.remove(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    checkpointer = ocp.PyTreeCheckpointer()
    save_args = orbax_utils.save_args_from_target(checkpoint)
    checkpointer.save(path, checkpoint, save_args=save_args)


def _save_pkl(checkpoint: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(checkpoint, f)


def save_checkpoint(
    checkpoint: Dict[str, Any],
    paths: Dict[str, str],
    ckpt_format: str,
    overwrite: bool = True,
    save_legacy_pkl: bool = False,
) -> str:
    fmt = normalize_ckpt_format(ckpt_format)
    if fmt == "orbax":
        _save_orbax(checkpoint, paths["orbax_dir"], overwrite=overwrite)
        if save_legacy_pkl:
            _save_pkl(checkpoint, paths["legacy_pkl"])
        return "orbax"

    _save_pkl(checkpoint, paths["legacy_pkl"])
    return "pkl"


def _load_orbax(path: str) -> Dict[str, Any]:
    path = os.path.abspath(path)
    checkpointer = ocp.PyTreeCheckpointer()
    return checkpointer.restore(path, item=None)


def _load_pkl(path: str) -> Dict[str, Any]:
    with open(path, "rb") as f:
        return pickle.load(f)


def load_checkpoint(
    paths: Dict[str, str],
    prefer_format: str,
    allow_fallback: bool = True,
) -> Tuple[Dict[str, Any], str]:
    fmt = normalize_ckpt_format(prefer_format)

    if fmt == "orbax":
        if os.path.isdir(paths["orbax_dir"]):
            return _load_orbax(paths["orbax_dir"]), "orbax"
        if allow_fallback and os.path.isfile(paths["legacy_pkl"]):
            return _load_pkl(paths["legacy_pkl"]), "pkl"
    else:
        if os.path.isfile(paths["legacy_pkl"]):
            return _load_pkl(paths["legacy_pkl"]), "pkl"
        if allow_fallback and os.path.isdir(paths["orbax_dir"]):
            return _load_orbax(paths["orbax_dir"]), "orbax"

    raise FileNotFoundError(
        "Checkpoint not found. "
        f"orbax_dir={paths['orbax_dir']} legacy_pkl={paths['legacy_pkl']}"
    )
