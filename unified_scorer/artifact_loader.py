"""
artifact_loader.py — Load and validate all 6 model artifacts.
Handles mixed serialization: P2P uses joblib, Denial uses pickle.
"""

import importlib.util
import os
import pickle
import sys
from contextlib import contextmanager
from dataclasses import dataclass

import joblib
import numpy as np

from config import (
    DENIAL_ENCODER_PATH, DENIAL_MODEL_PATH, DENIAL_MODEL_VERSION,
    DENIAL_REASON_ENC_PATH, DENIAL_REASON_PATH, DENIAL_SRC_DIR,
    P2P_ENCODER_PATH, P2P_MODEL_PATH, P2P_MODEL_VERSION,
    P2P_SRC_DIR, P2P_TRAIN_DIST,
)

@contextmanager
def _model_context(src_dir: str):
    """
    Temporarily make src_dir's config.py the active 'config' module in
    sys.modules so that pickle/joblib deserialization imports resolve
    correctly (train.py, feature_engineering.py all do `from config import …`).
    Restores the original state on exit.
    """
    unified_config = sys.modules.get("config")          # save unified_scorer config
    # Evict previously cached sub-module imports that conflict
    stale = [k for k in list(sys.modules) if k in ("train", "feature_engineering")]
    saved_stale = {k: sys.modules.pop(k) for k in stale}

    # Load and activate the sub-module's config
    spec = importlib.util.spec_from_file_location("config", os.path.join(src_dir, "config.py"))
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.modules["config"] = mod

    # Make sure sub-module src_dir is at the front of sys.path
    prepended = src_dir not in sys.path
    if prepended:
        sys.path.insert(0, src_dir)
    try:
        yield
    finally:
        # Restore unified_scorer config
        if unified_config is not None:
            sys.modules["config"] = unified_config
        else:
            sys.modules.pop("config", None)
        # Restore stale evictions
        sys.modules.update(saved_stale)
        if prepended and src_dir in sys.path:
            sys.path.remove(src_dir)


@dataclass
class ModelBundle:
    """All 6 artifacts + metadata, validated and ready to score."""
    # P2P
    p2p_model:       object
    p2p_pipeline:    object
    p2p_train_dist:  np.ndarray | None
    # Denial
    denial_model:    object
    denial_reason:   object
    denial_pipeline: object
    denial_reason_pipeline: object
    # Versions
    p2p_version:     str
    denial_version:  str


def load_all(verbose: bool = True) -> ModelBundle:
    """
    Load all model artifacts. Raises FileNotFoundError with a clear message
    if any artifact is missing — prevents silent scoring failures.
    """
    def _check(path: str, name: str):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing artifact: {name}\n"
                f"  Expected: {path}\n"
                f"  Run the training pipeline first: python propensity_to_pay/main.py  OR  python denial_prediction/main.py"
            )

    # ── Validate all paths exist before loading anything ──────────────────────
    _check(P2P_MODEL_PATH,          "P2P binary model")
    _check(P2P_ENCODER_PATH,        "P2P feature pipeline")
    _check(DENIAL_MODEL_PATH,       "Denial binary model")
    _check(DENIAL_REASON_PATH,      "Denial reason model")
    _check(DENIAL_ENCODER_PATH,     "Denial binary encoder")
    _check(DENIAL_REASON_ENC_PATH,  "Denial reason encoder")

    # ── P2P artifacts: activate P2P config so train.py imports resolve ───────────
    if verbose:
        print("  Loading P2P artifacts     (joblib)...")
    with _model_context(P2P_SRC_DIR):
        p2p_model    = joblib.load(P2P_MODEL_PATH)
        p2p_pipeline = joblib.load(P2P_ENCODER_PATH)

    p2p_train_dist = None
    if os.path.exists(P2P_TRAIN_DIST):
        p2p_train_dist = np.load(P2P_TRAIN_DIST)

    # ── Denial artifacts: activate Denial config for its train.py ────────────
    if verbose:
        print("  Loading Denial artifacts  (pickle)...")
    with _model_context(DENIAL_SRC_DIR):
        with open(DENIAL_MODEL_PATH,      "rb") as f: denial_model    = pickle.load(f)
        with open(DENIAL_REASON_PATH,     "rb") as f: denial_reason   = pickle.load(f)
        with open(DENIAL_ENCODER_PATH,    "rb") as f: denial_pipeline = pickle.load(f)
        with open(DENIAL_REASON_ENC_PATH, "rb") as f: denial_reason_pipeline = pickle.load(f)

    if verbose:
        print(f"  ✅ All 6 artifacts loaded.")
        print(f"     P2P version    : {P2P_MODEL_VERSION}")
        print(f"     Denial version : {DENIAL_MODEL_VERSION}")

    return ModelBundle(
        p2p_model       = p2p_model,
        p2p_pipeline    = p2p_pipeline,
        p2p_train_dist  = p2p_train_dist,
        denial_model    = denial_model,
        denial_reason   = denial_reason,
        denial_pipeline = denial_pipeline,
        denial_reason_pipeline = denial_reason_pipeline,
        p2p_version     = P2P_MODEL_VERSION,
        denial_version  = DENIAL_MODEL_VERSION,
    )
