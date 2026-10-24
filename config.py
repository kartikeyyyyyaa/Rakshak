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
DRAIN_BASE = 0.62        # battery %/s while flying, calm, 1x drain
RESERVE = 9.0            # % battery kept as a safety margin for return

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
ALT_NOMINAL = 50.0       # assumed flight altitude, m (sim has no z-axis)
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
