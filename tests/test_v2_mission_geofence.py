"""v2: organiser mission file, polygon geofence, polygon-aware coverage."""

import json
import os
import tempfile
import unittest

import config
from flight.geo import ArenaFrame
from mission import geometry as geo
from mission import mission_file as mf

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE = os.path.join(HERE, "missions", "sample_flood_zone.plan")


class ConfigGuard(unittest.TestCase):
    """Missions rewrite the arena in `config`; put it back after every test."""
    KEYS = ("WORLD_W", "WORLD_H", "HOME", "BOUNDARY")

    def setUp(self):
        self._saved = {k: getattr(config, k) for k in self.KEYS}

    def tearDown(self):
        for k, v in self._saved.items():
            setattr(config, k, v)


def _write(tmp, name, text):
    p = os.path.join(tmp, name)
    with open(p, "w") as f:
        f.write(text)
    return p


class TestGeometry(unittest.TestCase):
    SQ = [(0, 0), (100, 0), (100, 100), (0, 100)]
    L = [(0, 0), (100, 0), (100, 40), (40, 40), (40, 100), (0, 100)]     # concave

    def test_area_and_contains(self):
        self.assertAlmostEqual(geo.area(self.SQ), 10_000)
        self.assertTrue(geo.contains(self.SQ, 50, 50))
        self.assertFalse(geo.contains(self.SQ, 150, 50))
        self.assertTrue(geo.contains(self.SQ, 0, 50))                 # edge = inside
        self.assertFalse(geo.contains(self.L, 70, 70))                # the notch

    def test_margin(self):
        self.assertTrue(geo.inside_with_margin(self.SQ, 50, 50, 10))
        self.assertFalse(geo.inside_with_margin(self.SQ, 5, 50, 10))

    def test_self_intersection_detected(self):
        bow = [(0, 0), (100, 100), (100, 0), (0, 100)]
        self.assertFalse(geo.is_simple(bow))
        self.assertTrue(geo.is_simple(self.L))

    def test_concave_lane_splits_and_safe_lanes_keep_margin(self):
        self.assertEqual(len(geo.lane_segments(self.L, 20)), 1)
        segs = geo.lane_segments_safe(self.L, 70, margin=5)
        self.assertEqual(len(segs), 1)
        lo, hi = segs[0]
        self.assertLessEqual(hi, 35 + 1e-6)                           # stops before the notch
        for y in (lo, (lo + hi) / 2, hi):
            self.assertGreaterEqual(geo.dist_to_boundary(self.L, 70, y), 5 - 1e-6)


class TestMissionFile(ConfigGuard):
    def test_sample_plan_loads_and_validates(self):
        m = mf.load(SAMPLE)
        self.assertEqual(len(m.boundary_ll), 5)
        self.assertTrue(7.5 < m.area_ha < 9.0)
        self.assertEqual(m.warnings, [])
        # arena origin is the boundary's north-west corner
        x0, y0, _, _ = geo.bbox(m.boundary_xy)
        self.assertAlmostEqual(x0, 0.0, places=2)
        self.assertAlmostEqual(y0, 0.0, places=2)

    def test_same_boundary_in_every_format(self):
        ref = mf.load(SAMPLE)
        ll = ref.boundary_ll
        with tempfile.TemporaryDirectory() as tmp:
            gj = {"type": "FeatureCollection", "features": [
                {"type": "Feature", "properties": {},
                 "geometry": {"type": "Polygon",
                              "coordinates": [[[lon, lat] for lat, lon in ll + [ll[0]]]]}},
                {"type": "Feature", "properties": {"role": "home"},
                 "geometry": {"type": "Point", "coordinates": [ref.home_ll[1], ref.home_ll[0]]}}]}
            paths = [_write(tmp, "a.geojson", json.dumps(gj)),
                     _write(tmp, "b.poly", "\n".join(f"{a} {b}" for a, b in ll)),
                     os.path.join(HERE, "missions", "sample_flood_zone.kml")]
            for p in paths:
                m = mf.load(p, home=ref.home_ll)
                self.assertAlmostEqual(m.area_m2, ref.area_m2, delta=1.0, msg=p)

    def test_fail_closed(self):
        f = ArenaFrame(23.26, 77.41)
        with tempfile.TemporaryDirectory() as tmp:
            bad = {
                "utm.csv": "lat,lon\n2575000,770000\n2575100,770000\n2575100,770100\n",
                "two.csv": "lat,lon\n23.26,77.41\n23.261,77.41\n",
                "bow.csv": "\n".join("%.7f,%.7f" % f.to_gps(x, y) for x, y in
                                     [(0, 0), (100, 100), (100, 0), (0, 100)]),
                "huge.csv": "\n".join("%.7f,%.7f" % f.to_gps(x, y) for x, y in
                                      [(0, 0), (500, 0), (500, 500), (0, 500)]),
                "x.shp": "whatever",
            }
            for name, text in bad.items():
                with self.assertRaises(mf.MissionError, msg=name):
                    mf.load(_write(tmp, name, text))
            far = "\n".join("%.7f,%.7f" % f.to_gps(x, y) for x, y in
                            [(0, 0), (200, 0), (200, 200), (0, 200)])
            p = _write(tmp, "far.csv", far)
            with self.assertRaises(mf.MissionError):
                mf.load(p, home=f.to_gps(100, 400))                   # pad 200 m outside


class TestPolygonMission(ConfigGuard):
    def test_routes_stay_inside_and_a_mission_has_no_fence_breach(self):
        m = mf.load(SAMPLE)
        mf.apply_to_config(m, config)
        import scenarios
        from swarm import Swarm
        w, kills = scenarios.build("dense", seed=3)
        s = Swarm(w, kill_events=kills)
        poly = config.BOUNDARY
        for d in w.drones:
            for (x, y) in d.route:
                self.assertTrue(geo.inside_with_margin(poly, x, y, config.GEOFENCE_MARGIN),
                                f"{d.id} waypoint ({x:.0f},{y:.0f}) too close to the fence")
        for p in w.survivors:
            self.assertTrue(geo.contains(poly, p.x, p.y))
        while not s.ended and w.t < config.MAX_TIME:
            s.step(config.DT)
        met = s.metrics()
        self.assertEqual(met["geofence_breaches"], 0)
        self.assertGreaterEqual(met["coverage"], 98)
        self.assertEqual(met["drones_alive"], 3)

    def test_area_balanced_bands(self):
        m = mf.load(SAMPLE)
        mf.apply_to_config(m, config)
        from brain.coverage import CoverageLedger
        from sim.world import Drone
        ds = [Drone(id=f"D{i}", name="", x=0, y=0) for i in (1, 2, 3)]
        CoverageLedger().partition(ds)
        areas = []
        for d in ds:
            x0, x1 = d.band[0] * config.WORLD_W, d.band[1] * config.WORLD_W
            xs = [x0 + (x1 - x0) * (k + 0.5) / 50 for k in range(50)]
            areas.append(sum(sum(h - l for l, h in geo.lane_segments(config.BOUNDARY, x))
                             for x in xs) * (x1 - x0) / 50)
        self.assertLess(max(areas) / min(areas), 1.15)


if __name__ == "__main__":
    unittest.main()
