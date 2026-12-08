"""Arena metres <-> GPS (WGS84).

World convention used everywhere in the brain: x = metres EAST, y = metres
SOUTH, origin at the arena's north-west corner (so the pad sits at the bottom
of the map). Over a 316 m arena a local tangent-plane (equirectangular)
approximation is accurate to millimetres, so no projection library is needed.
"""

import math

import config

R_EARTH = 6378137.0   # WGS84 equatorial radius, m


class ArenaFrame:
    def __init__(self, origin_lat, origin_lon):
        self.lat0 = origin_lat
        self.lon0 = origin_lon
        self._coslat = math.cos(math.radians(origin_lat))

    @classmethod
    def from_home(cls, home_lat, home_lon, home_xy=None):
        """Anchor the arena on the launch pad's surveyed GPS position."""
        hx, hy = config.HOME if home_xy is None else home_xy
        lat0 = home_lat + math.degrees(hy / R_EARTH)                 # origin is hy m north
        lon0 = home_lon - math.degrees(hx / (R_EARTH * math.cos(math.radians(home_lat))))
        return cls(lat0, lon0)

    def to_gps(self, x, y):
        """(x east, y south) metres -> (lat, lon) degrees."""
        lat = self.lat0 + math.degrees(-y / R_EARTH)
        lon = self.lon0 + math.degrees(x / (R_EARTH * self._coslat))
        return lat, lon

    def to_local(self, lat, lon):
        """(lat, lon) degrees -> (x east, y south) metres."""
        north = math.radians(lat - self.lat0) * R_EARTH
        east = math.radians(lon - self.lon0) * R_EARTH * self._coslat
        return east, -north
