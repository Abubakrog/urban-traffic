"""Path setup: project-local packages live in .pkgs (pip install --target)."""
import os, sys
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(k, "2")     # keeps memory per process low
from pathlib import Path
ROOT = Path(__file__).resolve().parent
PKGS = ROOT / ".pkgs"
if PKGS.exists() and str(PKGS) not in sys.path:
    sys.path.insert(0, str(PKGS))
import sumo  # noqa: E402
SUMO_HOME = Path(sumo.SUMO_HOME)
os.environ["SUMO_HOME"] = str(SUMO_HOME)
DATA = ROOT / "data"
NET = DATA / "net" / "area.net.xml"
BBOX = (-0.134, 51.460, -0.088, 51.4925)   # W S E N
