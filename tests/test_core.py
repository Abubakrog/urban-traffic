"""python -m unittest discover tests"""
import sys, unittest; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.scenarios import *
from engine.vision import track, STRIDE

class Vision(unittest.TestCase):
    def test_tracker_separates_moving_and_parked(self):
        f = [np.array([[10 + 5 * k, 50, 40 + 5 * k, 70, .9, 2], [200, 100, 240, 130, .8, 2]], float) for k in range(30)]
        t = track(f, 352, 288); self.assertEqual(len(t), 2); d = sorted(abs(x["pts"][-1][1] - x["pts"][0][1]) for x in t)
        self.assertEqual(d[0], 0); self.assertGreater(d[1], 100)
    def test_tracker_survives_missed_frames(self):
        f = [np.array([[10 + 4 * k, 50, 40 + 4 * k, 70, .9, 2]], float) if k % 5 else np.zeros((0, 6)) for k in range(1, 30)]
        self.assertEqual(len(track(f, 352, 288)), 1)

class Roads(unittest.TestCase):
    @classmethod
    def setUpClass(c): c.S = load_static(); c.R = Router(c.S["E"]); c.cost = {e: d["len"] / d["v"] for e, d in c.S["E"].items()}; c.a, c.b = near(c.S, -.1236, 51.4712), near(c.S, -.0928, 51.4688)
    def test_alternatives_are_connected_and_different(self):
        A = self.R.alternatives(self.a, self.b, self.cost); self.assertEqual(len(A), 3)
        for p in A:
            self.assertEqual((p[0], p[-1]), (self.a, self.b))
            for x, y in zip(p, p[1:]): self.assertIn(y, self.S["E"][x]["out"])
        self.assertLess(len(set(A[0]) & set(A[1])) / len(A[0]), .9)
    def test_router_avoids_closed_road(self):
        p, _ = self.R.path(self.a, self.b, self.cost); bad = p[len(p) // 2]; q, _ = self.R.path(self.a, self.b, self.cost, {bad}); self.assertNotIn(bad, q)

class City(unittest.TestCase):
    def test_routes_are_drivable_in_sumo(self):
        s = Sim("fixed", 1, 3.0, .01); rng = np.random.default_rng(3); ed = near(s.S, -.0928, 51.4688); bad = []; n = 0
        for a in rng.choice(s.mon, 250, replace=False):
            for b in (ed, rng.choice(s.mon)):
                p, _ = s.router.path(a, b, s.costs(True))
                if not p or a == b: continue
                n += 1; L.route.add(f"t{n}", p)
                try: L.vehicle.add(f"t{n}", f"t{n}", typeID="ambulance", departLane="best"); L.vehicle.remove(f"t{n}")
                except L.TraCIException as ex: bad.append(str(ex))
        s.close(); self.assertGreater(n, 200); self.assertEqual(bad, [])
    def test_breakdown_is_found_and_signals_stay_safe(self):
        s = Sim("ai", 5, 17.0, .5, warm=300); e = incident_edges(s.S, 5, 6); i = None
        for _ in range(420):
            for k in e:
                i = i or s.add_incident(k, 600, True)
            before = {t: L.trafficlight.getRedYellowGreenState(t) for t in s.tl}; s.step()
            for t, b in before.items():                                   # a protected green must pass through amber before red
                for x, y in zip(b, L.trafficlight.getRedYellowGreenState(t)): self.assertFalse(x in "Gg" and y == "r", t)
            if i and i["found"]: break
        s.close(); self.assertIsNotNone(i); self.assertIsNotNone(i["found"]); 
if __name__ == "__main__": unittest.main()
