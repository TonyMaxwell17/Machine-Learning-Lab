"""Central project-root-relative configuration for A320 Fuel Study V12.

Zero hardcoded machine-specific paths: every path is resolved relative to the
repository root (the parent directory of `scripts/`).
"""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parent.parent

SCRIPTS_DIR = ROOT / "scripts"
MANUSCRIPT_DIR = ROOT / "manuscript"
DATA_DIR = ROOT / "data"
DATA_UPSTREAM = DATA_DIR / "upstream"
DATA_DERIVED = DATA_DIR / "derived"
DATA_SPLITS = DATA_DIR / "splits"
DATA_PROV = DATA_DIR / "provenance"

MODELS_DIR = ROOT / "models"
CKPT_DIR = MODELS_DIR / "checkpoints"

RESULTS_DIR = ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
PRED_DIR = RESULTS_DIR / "predictions"

FIGURES_DIR = ROOT / "figures"
TESTS_DIR = ROOT / "tests"
LOGS_DIR = ROOT / "logs"

# Physical & experimental constants (single source of truth)
T_STEPS = 16
PRIOR_BURN_RATE = 0.6793  # kg/s, fitted exclusively on Apr-Aug training fuel rates
R_AIR = 287.05            # J / (kg K)
GAMMA = 1.4
SEEDS = [17, 29, 43, 59, 73]
TAGS = ["B6", "B4", "IAE", "PS"]
TAG_LABELS = {
    "B6": "OpenAP CFM56-5B6/P",
    "B4": "OpenAP CFM56-5B4",
    "IAE": "OpenAP V2527-A5",
    "PS": "Poll-Schumann (0.025 det.)",
}

# Observational instrumentation tiers: (name, eps_kg, eta_frac)
SENSOR_TIERS = [
    ("Operational ACARS", 50.0, 0.0032),
    ("Refined ACARS", 5.0, 0.0020),
    ("Upgraded QAR", 1.0, 0.0005),
    ("Flight-Test Grade", 0.05, 0.0002),
    ("Ideal Sensors", 0.0, 0.0),
]

# Uncertainty prior baselines
SIGMA_T_BASE_K = 1.46
SIGMA_M_BASE_T = 3.85
MASS_CLIP_LO_KG = 46000.0
MASS_CLIP_HI_KG = 77000.0


def ensure_dirs():
    for d in [
        MANUSCRIPT_DIR, DATA_UPSTREAM, DATA_DERIVED, DATA_SPLITS, DATA_PROV,
        CKPT_DIR, METRICS_DIR, PRED_DIR, FIGURES_DIR, TESTS_DIR, LOGS_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)


def get_torch_device(prefer_cuda=True):
    import torch
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def get_physics_python():
    """Return executable path for physics solver (OpenAP + pycontrails).
    Uses PHYSICS_PYTHON env var if set, otherwise checks current interpreter.
    """
    env_py = os.environ.get("PHYSICS_PYTHON")
    if env_py and Path(env_py).exists():
        return env_py
    # Try current interpreter first
    return sys.executable
