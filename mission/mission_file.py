"""Load and validate the organiser's mission file -- fail closed.

The NIDAR brief hands over the mission file and boundary only at setup
(5 minutes, two people). We do not know the exact format in advance, so
this loader accepts the formats ground-control tools actually export and
refuses anything it cannot interpret unambiguously:

  .plan       QGroundControl plan (JSON): geoFence.polygons[*].polygon, or
              mission items if no fence is present
  .waypoints  QGC WPL 110 text (Mission Planner): lat/lon columns
  .poly       Mission Planner fence/polygon text: "lat lon" per line
  .geojson / .json   a Polygon / MultiPolygon / Feature(Collection)
  .kml        <Polygon><outerBoundaryIs>...<coordinates>lon,lat[,alt] ...
  .csv / .txt "lat,lon" per line (header allowed)

Validation (any failure raises MissionError -- never guess):
  * 3+ distinct vertices, lat in [-90, 90], lon in [-180, 180]
  * WGS-84 decimal degrees only; values that look like UTM metres are
    rejected rather than reinterpreted
  * simple polygon (no self-intersection)
  * area between MIN_AREA_M2 and MAX_AREA_M2 (brief: "up to 10 ha"; we allow
    a 10 % tolerance before refusing)
  * the launch pad, if given, lies inside the boundary or within
    PAD_OUTSIDE_TOL_M of it (pads are often on the edge)

The result is a frozen `Mission`: id, sha256 of the file, boundary in
lat/lon and in arena metres, area, and an `ArenaFrame` anchored on the pad.
"""

import csv
import hashlib
import io
import json
import math
import os
import re
from dataclasses import dataclass, field

from flight.geo import ArenaFrame
from mission import geometry as geo

MIN_AREA_M2 = 500.0
MAX_AREA_M2 = 110_000.0          # 10 ha + 10 %
PAD_OUTSIDE_TOL_M = 30.0


class MissionError(ValueError):
    pass


@dataclass
class Mission:
    mission_id: str
    sha256: str
    source: str
    boundary_ll: list            # [(lat, lon), ...] as given (closing point removed)
    home_ll: tuple               # (lat, lon) of the pad
    frame: ArenaFrame
    boundary_xy: list = field(default_factory=list)   # arena metres
    area_m2: float = 0.0
    warnings: list = field(default_factory=list)

    @property
    def area_ha(self):
        return self.area_m2 / 10_000.0

    def summary(self):
        x0, y0, x1, y1 = geo.bbox(self.boundary_xy)
        return {"mission_id": self.mission_id, "sha256": self.sha256[:16],
                "vertices": len(self.boundary_ll), "area_ha": round(self.area_ha, 3),
                "extent_m": (round(x1 - x0, 1), round(y1 - y0, 1)),
                "home": self.home_ll, "warnings": self.warnings}


# --- parsers --------------------------------------------------------------
def _num(s):
    return float(str(s).strip())


def _parse_plan(text):
    d = json.loads(text)
    fence = (d.get("geoFence") or {}).get("polygons") or []
    incl = [p for p in fence if p.get("inclusion", True)]
    if incl:
        return [(float(a), float(b)) for a, b in incl[0]["polygon"]], _plan_home(d)
    items = (d.get("mission") or {}).get("items") or []
    pts = []
    for it in items:
        p = it.get("params") or []
        if len(p) >= 7 and p[4] and p[5]:
            pts.append((float(p[4]), float(p[5])))
    return pts, _plan_home(d)


def _plan_home(d):
    h = (d.get("mission") or {}).get("plannedHomePosition")
    return (float(h[0]), float(h[1])) if h and len(h) >= 2 else None


def _parse_waypoints(text):
    pts, home = [], None
    for line in text.splitlines():
        if not line.strip() or line.startswith("QGC"):
            continue
        f = re.split(r"\s+", line.strip())
        if len(f) < 11:
            continue
        lat, lon = _num(f[8]), _num(f[9])
        if int(f[0]) == 0:
            home = (lat, lon)                # item 0 is home in WPL 110
            continue
        if lat or lon:
            pts.append((lat, lon))
    return pts, home


def _parse_poly(text):
    pts = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        f = re.split(r"[\s,]+", line)
        if len(f) >= 2:
            pts.append((_num(f[0]), _num(f[1])))
    return pts, None


def _parse_geojson(text):
    d = json.loads(text)
    if d.get("type") == "FeatureCollection":
        feats = d.get("features") or []
        home = None
        poly = None
        for f in feats:
            g = f.get("geometry") or {}
            props = f.get("properties") or {}
            if g.get("type") == "Point" and (props.get("role") in ("home", "pad", "launch")
                                             or props.get("name", "").lower() in ("home", "pad")):
                home = (g["coordinates"][1], g["coordinates"][0])
            elif g.get("type") in ("Polygon", "MultiPolygon") and poly is None:
                poly = g
        if poly is None:
            raise MissionError("GeoJSON has no Polygon feature")
        return _geojson_ring(poly), home
    if d.get("type") == "Feature":
        return _geojson_ring(d["geometry"]), None
    return _geojson_ring(d), None


def _geojson_ring(g):
    if g.get("type") == "Polygon":
        ring = g["coordinates"][0]
    elif g.get("type") == "MultiPolygon":
        if len(g["coordinates"]) != 1:
            raise MissionError("MultiPolygon with several parts: ambiguous boundary")
        ring = g["coordinates"][0][0]
    else:
        raise MissionError(f"unsupported GeoJSON geometry {g.get('type')}")
    return [(float(c[1]), float(c[0])) for c in ring]     # GeoJSON is lon, lat


def _parse_kml(text):
    m = re.search(r"<Polygon>.*?<coordinates>(.*?)</coordinates>", text, re.S | re.I)
    if not m:
        raise MissionError("KML has no <Polygon> coordinates")
    pts = []
    for tok in m.group(1).split():
        f = tok.split(",")
        pts.append((_num(f[1]), _num(f[0])))               # KML is lon,lat[,alt]
    home = None
    hm = re.search(r"<Placemark>\s*<name>\s*(home|pad|launch)\s*</name>.*?<Point>\s*"
                   r"<coordinates>(.*?)</coordinates>", text, re.S | re.I)
    if hm:
        f = hm.group(2).strip().split(",")
        home = (_num(f[1]), _num(f[0]))
    return pts, home


def _parse_csv(text):
    pts = []
    for row in csv.reader(io.StringIO(text)):
        if len(row) < 2:
            continue
        try:
            pts.append((_num(row[0]), _num(row[1])))
        except ValueError:
            continue                                        # header line
    return pts, None


PARSERS = {".plan": _parse_plan, ".waypoints": _parse_waypoints, ".poly": _parse_poly,
           ".geojson": _parse_geojson, ".json": _parse_geojson, ".kml": _parse_kml,
           ".csv": _parse_csv, ".txt": _parse_poly}


# --- validation -----------------------------------------------------------
def _clean(pts):
    out = []
    for p in pts:
        if not out or (abs(p[0] - out[-1][0]) > 1e-9 or abs(p[1] - out[-1][1]) > 1e-9):
            out.append(p)
    if len(out) > 1 and abs(out[0][0] - out[-1][0]) < 1e-9 and abs(out[0][1] - out[-1][1]) < 1e-9:
        out.pop()                                           # drop the closing vertex
    return out


def validate(pts, home=None, source="?", raw=b""):
    pts = _clean(pts)
    if len(pts) < 3:
        raise MissionError(f"boundary needs 3+ distinct vertices, got {len(pts)}")
    for lat, lon in pts:
        if abs(lat) > 90 or abs(lon) > 180:
            raise MissionError(f"vertex ({lat}, {lon}) is not WGS-84 degrees "
                               "(UTM / metres?) -- refusing to guess the frame")
    warnings = []
    if home is None:
        lat = sum(p[0] for p in pts) / len(pts)
        lon = sum(p[1] for p in pts) / len(pts)
        home = (lat, lon)
        warnings.append("no pad position in the file: using the boundary centroid -- "
                        "enter the surveyed pad position before arming")
    frame = ArenaFrame(home[0], home[1])
    xy = [frame.to_local(lat, lon) for lat, lon in pts]
    # re-anchor so the arena origin is the north-west corner of the boundary box
    x0, y0, _, _ = geo.bbox(xy)
    frame = ArenaFrame(*frame.to_gps(x0, y0))
    xy = [frame.to_local(lat, lon) for lat, lon in pts]
    if not geo.is_simple(xy):
        raise MissionError("boundary edges cross each other (self-intersecting polygon)")
    a = geo.area(xy)
    if a < MIN_AREA_M2:
        raise MissionError(f"area {a:.0f} m^2 is implausibly small -- wrong units?")
    if a > MAX_AREA_M2:
        raise MissionError(f"area {a / 1e4:.2f} ha exceeds the 10 ha brief (+10 %)")
    hx, hy = frame.to_local(*home)
    if not geo.contains(xy, hx, hy):
        d = geo.dist_to_boundary(xy, hx, hy)
        if d > PAD_OUTSIDE_TOL_M:
            raise MissionError(f"launch pad is {d:.0f} m outside the boundary")
        warnings.append(f"launch pad is {d:.1f} m outside the boundary edge")
    digest = hashlib.sha256(raw or repr(pts).encode()).hexdigest()
    return Mission(mission_id=f"M-{digest[:8]}", sha256=digest, source=source,
                   boundary_ll=pts, home_ll=tuple(home), frame=frame,
                   boundary_xy=[(round(x, 3), round(y, 3)) for x, y in xy],
                   area_m2=a, warnings=warnings)


def load(path, home=None):
    """Parse + validate a mission file. `home` (lat, lon) overrides the file."""
    ext = os.path.splitext(path)[1].lower()
    if ext not in PARSERS:
        raise MissionError(f"unsupported mission file type '{ext}' "
                           f"(known: {', '.join(sorted(PARSERS))})")
    with open(path, "rb") as f:
        raw = f.read()
    text = raw.decode("utf-8-sig", errors="strict")
    pts, file_home = PARSERS[ext](text)
    return validate(pts, home or file_home, source=os.path.basename(path), raw=raw)


def apply_to_config(mission, cfg):
    """Point the brain's arena at this mission: world size = boundary box,
    BOUNDARY = the polygon, HOME = the pad. Call before building the swarm."""
    x0, y0, x1, y1 = geo.bbox(mission.boundary_xy)
    cfg.WORLD_W = math.ceil(x1 + 1.0)
    cfg.WORLD_H = math.ceil(y1 + 1.0)
    cfg.BOUNDARY = list(mission.boundary_xy)
    cfg.HOME = mission.frame.to_local(*mission.home_ll)
    return cfg
