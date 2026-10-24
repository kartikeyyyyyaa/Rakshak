"""Phase 2: the multi-target tracker in brain/registry.py."""

import unittest

import config
from brain.geolocation import Fix
from brain.registry import SurvivorRegistry, Track


def fix(x, y, var=9.0):
    return Fix(x, y, var, var, 0.0, 0.9)


class TestRegistry(unittest.TestCase):
    def test_repeat_sightings_fuse_into_one_track(self):
        r = SurvivorRegistry()
        for dx in (0.0, 1.5, -1.0, 0.7):
            r.update([fix(100 + dx, 50 - dx)])
        self.assertEqual(len(r.tracks), 1)
        t = r.tracks[0]
        self.assertEqual(t.hits, 4)
        self.assertTrue(t.confirmed)
        self.assertLess(t.sxx, 9.0)                     # uncertainty shrank

    def test_variance_never_drops_below_the_floor(self):
        r = SurvivorRegistry()
        for _ in range(200):
            r.update([fix(10, 10)])
        t = r.tracks[0]
        self.assertGreaterEqual(min(t.sxx, t.syy), config.TRACK_VAR_FLOOR - 1e-9)

    def test_far_apart_people_are_two_tracks(self):
        r = SurvivorRegistry()
        r.update([fix(0, 0)])
        r.update([fix(80, 0)])
        self.assertEqual(len(r.tracks), 2)

    def test_two_people_in_one_frame_stay_distinct_forever(self):
        r = SurvivorRegistry()
        r.update([fix(50, 50), fix(54, 50)])            # close, but seen side by side
        self.assertEqual(len(r.tracks), 2)
        for _ in range(20):
            r.update([fix(52, 50)])                      # ambiguous later sightings
        self.assertEqual(len(r.tracks), 2)              # never merged

    def test_ghost_track_is_merged_into_the_real_one(self):
        r = SurvivorRegistry()
        a = Track("S1", 0.0, 0.0, 1.0, 1.0, hits=10)
        b = Track("S2", 3.0, 0.0, 9.0, 9.0, hits=1)
        r.tracks = [a, b]
        merges = r._merge_duplicates()
        self.assertEqual(merges, [("S2", "S1")])
        self.assertEqual(len(r.tracks), 1)
        self.assertEqual(r.tracks[0].hits, 11)

    def test_served_person_uses_the_tight_gate(self):
        # 3 m from a served person with 1 m error each: plausibly someone else -> keep
        r = SurvivorRegistry()
        r.tracks = [Track("S1", 0, 0, 1.0, 1.0, hits=9, delivered=True),
                    Track("S2", 3.0, 0, 1.0, 1.0, hits=4)]
        self.assertEqual(r._merge_duplicates(), [])
        # 2 m away: statistically the same served person -> fold in, stays delivered
        r.tracks = [Track("S1", 0, 0, 1.0, 1.0, hits=9, delivered=True),
                    Track("S3", 2.0, 0, 1.0, 1.0, hits=4)]
        self.assertEqual(r._merge_duplicates(), [("S3", "S1")])
        self.assertTrue(r.tracks[0].delivered)

    def test_anisotropic_fusion_tightens_both_axes(self):
        r = SurvivorRegistry()
        r.update([Fix(0, 0, 16.0, 1.0, 0.0, 0.9)])     # long in x
        r.update([Fix(0, 0, 1.0, 16.0, 0.0, 0.9)])     # long in y
        t = r.tracks[0]
        self.assertLess(t.sxx, 1.0 + 1e-6)
        self.assertLess(t.syy, 1.0 + 1e-6)

    def test_pending_delivery_needs_confirmation(self):
        r = SurvivorRegistry()
        r.update([fix(5, 5)])
        self.assertEqual(r.pending_delivery(), [])
        for _ in range(config.CONFIRM_HITS):
            r.update([fix(5, 5)])
        self.assertEqual(len(r.pending_delivery()), 1)


if __name__ == "__main__":
    unittest.main()
