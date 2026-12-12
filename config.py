"""Mission constants for the Rescue Swarm brain (Phase 0).

All units are SI: metres, seconds, m/s. Battery is a 0-100 percentage.
These are deliberately in one place so tuning is a one-line change and
Phase 5 (training across situations) can sweep them.
"""

# --- Arena ---------------------------------------------------------------
WORLD_W = 316.0          # flood zone is 10 ha = 316 x 316 m
WORLD_H = 316.0
HOME = (158.0, 302.0)    # launch / landing pad, bottom-centre

# --- Drone platform ------------------------------------------------------
SPEED = 15.0             # cruise speed, m/s
KITS_EACH = 4            # kits carried per drone (3 x 4 = 12 for 10 survivors)
DROP_DWELL = 1.1         # seconds hovering to release a kit

# --- Perception / sensing ------------------------------------------------
DETECT = 34.0            # detection radius in calm air, m
DETECT_PROB = 0.92       # per-step chance of detecting an in-range survivor
DUMMY_PENALTY = 0.85     # dummies are harder (no motion / thermal cue)

# --- Energy --------------------------------------------------------------
DRAIN_BASE = 0.62        # battery %/s in level cruise at SPEED, calm, 1x drain
RESERVE = 6.0            # % battery still in the pack on the pad (was a flat 9 % margin)
RETURN_MARGIN = 0.15     # + this share of the estimated trip home (estimate error, gusts):
                         # need = trip x 1.15 + RESERVE, so the margin grows with distance
FC_LOW_PCT = 25.0        # Pixhawk low-battery failsafe (BATT_LOW_MAH, tools/fc_setup.py). On real
                         # flights the brain's RESERVE defaults to this + 3, so the brain always
                         # brings a drone home before the autopilot's own RTL takes over
# Power by flight phase, relative to cruise (brain/energy.py). Default: median of our
# three ArduPilot SITL logs (cruise 30.9 A, hover 28.8 A, climb 31.9 A, descend 27.6 A).
# Replace with the real drone's: python -m fieldtest.flight_log <log>.BIN
PHASE_POWER = dict(cruise=1.0, hover=0.933, climb=1.033, descend=0.895)

# --- Coverage ------------------------------------------------------------
GRID_N = 22              # coverage grid cells per axis

# --- Simulation ----------------------------------------------------------
DT = 0.1                 # sim step, seconds
MAX_TIME = 600.0         # hard stop, seconds

# --- Fusion (Phase 2) ----------------------------------------------------
GATE = 16.0              # Mahalanobis^2 gate (chi-square, 2 dof, ~99.97%)
GATE_DELIVERED = 4.0     # tighter gate before folding a track into an already-served one
                         # (so a different person standing nearby is not absorbed)
CONFIRM_HITS = 3         # sightings before a track is "confirmed"
TRACK_VAR_FLOOR = 1.0    # m^2; GPS/calibration errors are correlated, so a track never
                         # claims better than ~1 m, however many sightings it has
ALT_NOMINAL = 40.0          # flight altitude, m -- matches rakshak-ml training (2.25 cm/px at 40 m)
REVISIT_SIGMA = 4.0      # a track above this positional 1-sigma wants another look

# --- Swarm mesh ------------------------------------------------------------
HB_PERIOD = 1.0          # s between heartbeats from each drone
LOSS_TIMEOUT = 1.6       # s of silence before peers declare a drone lost
SYNC_PERIOD = 1.0        # s between batched track-update syncs per drone
COV_PERIOD = 2.0         # s between coverage-ledger syncs per drone

# --- Planning (Phase 3) --------------------------------------------------
LANE_FACTOR = 1.4        # lane spacing = detect_radius * this (sweep overlap)
QUEUE_MAX = 4            # max survivors a drone will queue for delivery

# --- Failsafes (Phase 4) -------------------------------------------------
SEPARATION_MIN = 8.0     # min horizontal separation between drones, m
LINK_TIMEOUT = 6.0       # s of comms loss before the link-loss failsafe latches
MISSION_SOFT_LIMIT = 480.0   # s; soft mission-clock failsafe -> recall
GEOFENCE_MARGIN = 4.0    # m inside the arena edge that counts as a breach

# =========================================================================
# v2 additions (Dec 2026): competition scoring, delivery accuracy, traffic,
# mission file, perception link. Values marked (EST) are engineering
# estimates -- replace them with bench/flight measurements.
# =========================================================================

# --- NIDAR 2.0 RescueSwarm rules (rulebook v2.2) -------------------------
MISSION_MAX_S = 30 * 60      # 30-minute maximum flight time
FAST_BONUS_S = 15 * 60       # "fast completion" bonus: within half the max time
FLEET_MASS_MAX_KG = 25.0     # combined all-up weight of every deployed drone
KIT_MASS_KG = 0.200          # survival kit: 200 g
KIT_DIMS_M = (0.20, 0.10, 0.05)
PAD_SIZE_M = 3.6576          # 12 ft x 12 ft launch/landing area
MAX_SURVIVORS = 10

# --- Camera (matches rakshak-ml configs/deploy.yaml) ---------------------
CAM_W, CAM_H = 2304, 1296    # frame the perception service reports in
CAM_HFOV_DEG = 66.0          # nominal until the lens is calibrated
SCOUT_ALT = 40.0             # rakshak-ml model is trained at 40 m (2.25 cm/px)
VIEWS_MIN = 3.0              # every ground point must be in >= 3 camera frames on a search pass
                             # (P(detect) 1-(1-0.6)^3 = 0.94); pre-flight turns the measured
                             # detector fps into the fastest search speed that keeps this
CONFIRM_ALT = 15.0           # delivery-drone confirm stage (rakshak-ml "confirm")

# --- Delivery (closed loop) ----------------------------------------------
RELEASE_ALT = 4.0            # m above ground at release (EST: tune with drop tests)
DELIVERY_SIGMA_MAX = 2.0     # m; a track fuzzier than this is re-observed first
CONFIRM_DWELL = 1.5          # s hovering at the confirm stage
CONFIRM_SIGMA = 0.35         # m; 1-sigma of the visual-servo fix at the confirm stage (EST)
CONFIRM_PROB = 0.95          # P(confirm stage sees a real person that is there) (EST)
DECOY_REJECT_PROB = 0.92     # P(confirm stage rejects a decoy / false alarm) (EST)
VERIFY_DWELL = 1.0           # s watching the kit land
VERIFY_RADIUS = 3.0          # m; kit seen landing within this of the target -> DELIVERED
VERIFY_SEEN_PROB = 0.9       # P(camera sees where the kit landed) (EST)
BAY_JAM_PROB = 0.0           # P(release mechanism jams) per release (sim knob)
RETRY_ON_FAILED = True       # FAILED (kit still aboard / landed far) -> retry if kits allow
KIT_DRAG_CD = 1.05           # drag coefficient of the 20x10x5 cm box, flat face down (EST)
KIT_AREA_M2 = 0.20 * 0.10    # largest face, worst case
AIR_RHO = 1.20               # kg/m^3 (Indian plains, daytime)
RELEASE_JITTER = 0.25        # m 1-sigma of release-point error (hover hold) (EST)
WIND_REF_MS = 6.0            # m/s of wind at sim wind = 1.0

# --- Traffic management --------------------------------------------------
CPA_HORIZON = 6.0            # s look-ahead for closest point of approach
SEP_PLAN = 15.0              # m; predicted miss distance below this -> resolve
ALT_LAYER_STEP = 3.0         # m between per-drone cruise altitude layers (stays inside the model's +-6 m)
PAD_APPROACH_R = 25.0        # m; only one drone at a time inside this of the pad
HOLD_RING_R = 45.0           # m; others wait on this ring for a landing slot

# --- Mission file / geofence ---------------------------------------------
BOUNDARY = None              # None = the WORLD_W x WORLD_H rectangle; else [(x, y), ...]
GEOFENCE_PLAN_MARGIN = 6.0   # m; routes are planned at least this far inside the fence

# --- Perception link (rakshak-ml runtime -> brain) -----------------------
PERCEPTION_PORT = 14650      # detections / status JSON from rakshak_ml.runtime.service
HEIGHT_PORT = 14652          # brain -> perception: {"height_agl_m": ...}
PERCEPTION_TIMEOUT = 2.0     # s with no message = perception is DOWN (not "nobody there")

# --- Roles and real-time vertical costs (strategy study, Dec 2026) -------
# Drone.role: "both" (scout + deliver, default), "scout" (search only) or
# "deliver" (waits at a staging point, flies only deliveries).
DEFER_DELIVERY = False       # True = whole area searched first, then deliver;
                             # "own" = each drone delivers once its own lanes are done
STAGING = None               # (x, y) where idle delivery drones wait; None = area centre
DESCEND_TO_CONFIRM_S = 0.0   # extra seconds: cruise -> confirm height (real: ~12 s)
DESCEND_TO_RELEASE_S = 0.0   # extra seconds: confirm -> release height (real: ~7 s)
CLIMB_AFTER_DROP_S = 0.0     # extra seconds: release -> cruise height (real: ~14 s)
LAND_S = 0.0                 # extra seconds to descend and land on the pad (real: ~20 s)

# Detector classes that mean "a person" (all others -- boat, buoy, car ... from a
# multi-class model such as SeaDronesSee or COCO -- are ignored by PerceptionLink).
PERSON_CLASSES = (0,)
CONFIRM_MAX_AGE_S = 3.0      # s; a confirm look uses confirm frames at most this old (3 fps camera;
                             # flight profiles for slow desktop detectors raise it)
MIN_PROJECT_ALT = 10.0       # m; frames taken lower than this make no geotags (pad, take-off,
                             # landing; the confirm look is at 15 m, the release at 4 m)

# Task leases: an awarded survivor is held by one drone only while that drone is
# making progress. Lease = LEASE_BASE_S + LEASE_TRAVEL_FACTOR x its travel time,
# renewed when it reaches the survivor (DROP). An expired lease goes back to the
# auction and that drone may not re-bid on it for LEASE_COOLDOWN_S.
LEASE_BASE_S = 60.0
LEASE_TRAVEL_FACTOR = 2.0
LEASE_DROP_S = 120.0
LEASE_COOLDOWN_S = 30.0
LOW_HOP_R = 60.0             # m; next survivor this close -> fly there at the confirm height
                             # instead of climbing to cruise and back (0 = off; set 0 if the
                             # field has obstacles near CONFIRM_ALT)
PRELAND_ALT = 15.0           # m; drones waiting for the pad descend to this at their hold point (None = off)
HOLD_LOW_MAX_S = 15.0        # a low drone waits at most this long for traffic above to pass
AGENT_PORT = 14670           # ground port for drone agent fixes over UDP (+10 per drone)

# --- Adaptive release height (brain/release_height.py, 11 Dec 2026) --------
# The kit is released from the height worth the most: expected NIDAR kit points
# minus DROP_TIME_VALUE x seconds spent coming down and climbing back. Calm air ->
# higher and faster; wind -> down to RELEASE_ALT. Heights are above the surface
# under the survivor. If the drone cannot get lower (something under it, or the
# descent stalls), it releases from where it is, re-aimed for that height.
RELEASE_ADAPTIVE = True      # False = always RELEASE_ALT (old behaviour)
RELEASE_STEP = 0.5           # m between candidate heights
DROP_TIME_VALUE = 0.03       # kit points one second is worth (0.03 = 1 point per 33 s)
WIND_EST_SIGMA = 0.7         # m/s, error of the EKF wind estimate (EST)
WIND_UNKNOWN_SIGMA = 3.0     # m/s, used when no WIND message has arrived
KIT_CD_SIGMA = 0.25          # relative error of KIT_DRAG_CD until drop tests fit it (EST)
GUST_FRAC = 0.15             # gusts: this share of the predicted drift (EST)
RELEASE_CLEARANCE = 3.0      # m kept between the drone and anything under it
ALT_STALL_S = 8.0            # s of a descent making no progress -> release from here
RANGE_FRESH_S = 1.0          # s a downward rangefinder reading stays valid
SIM_OBSTACLE_FRAC = 0.0      # sim: share of survivors with a tree / roof over their drop spot
