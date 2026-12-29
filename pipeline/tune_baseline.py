"""Give the fixed-time baseline a fair chance: Webster cycles/splits + coordinated offsets, tuned on the historical peak hour."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env import *
import json, subprocess, numpy as np
d = json.load(open(DATA/"net/demand.json")); rng = np.random.default_rng(1); f = max(d["hourly"]) * .8; v = []
for r in d["routes"]:
    for t in rng.uniform(0, 3600, rng.poisson(r["daily"] * f)): v.append((t, r["edges"]))
v.sort(key=lambda a: a[0]); rou = DATA/"raw/peak.rou.xml"
rou.write_text("<routes>\n" + "\n".join(f'<vehicle id="{i}" depart="{t:.0f}"><route edges="{" ".join(e)}"/></vehicle>' for i, (t, e) in enumerate(v)) + "\n</routes>")
T, env = SUMO_HOME/"tools", {**os.environ, "PYTHONPATH": str(PKGS)}
run = lambda *a: subprocess.run([sys.executable, *map(str, a)], check=True, env=env, stdout=subprocess.DEVNULL)
run(T/"tlsCycleAdaptation.py", "-n", NET, "-r", rou, "-o", DATA/"net/tls_webster.add.xml", "-b", "0", "--min-cycle", "50", "--max-cycle", "120", "-g", "6")
run(T/"tlsCoordinator.py", "-n", NET, "-r", rou, "-a", DATA/"net/tls_webster.add.xml", "-o", DATA/"net/tls_offsets.add.xml")
print("vehicles", len(v))
