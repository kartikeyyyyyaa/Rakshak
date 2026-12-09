# Flight log analysis

## 00000001.BIN

Airborne 358.3 s in 1 flight(s); cruise height 37.0 m.
Battery used 90 % (RemPct), 0.2512 %/s while flying; about 5.3 min to 20 %. Lowest voltage 12.2 V.

| phase | share % | mean speed m/s | mean current A |
|---|---|---|---|
| climb | 17.8 | 3.86 | 32.08 |
| cruise | 32.2 | 8.61 | 30.89 |
| descend | 26.0 | 0.1 | 27.64 |
| hover | 21.6 | 0.05 | 28.82 |
| transition | 2.5 | 2.01 | 29.44 |

Climb 2.44 m/s, descent 1.49 m/s.

| leg | from m | to m | measured s | from rates s | config now |
|---|---|---|---|---|---|
| DESCEND_TO_CONFIRM_S | 37.0 | 15.0 | 14.2 | 14.8 | 0.0 |
| DESCEND_TO_RELEASE_S | 15.0 | 4.0 | 6.8 | 7.4 | 0.0 |
| CLIMB_AFTER_DROP_S | 4.0 | 37.0 | 27.1 | 13.5 | 0.0 |
| LAND_S | 37.0 | 0.3 | 37.1 | 24.6 | 0.0 |

GPS: min 10 sats, max HDOP 1.21.
Vibration: max 1.5, p95 0.1, clips 0.

### Paste into config.py (check first)

```
DRAIN_BASE = 0.251  # measured, RemPct (now 0.62)
DESCEND_TO_CONFIRM_S = 14.2  # measured (now 0.0)
DESCEND_TO_RELEASE_S = 6.8  # measured (now 0.0)
CLIMB_AFTER_DROP_S = 13.5  # from climb rate; measured 27.1 s includes the slow last metres flown while cruising (now 0.0)
LAND_S = 37.1  # measured (now 0.0)
SPEED = 9.86  # median cruise ground speed (now 15.0)
```

## 00000001.BIN

Airborne 374.7 s in 1 flight(s); cruise height 40.0 m.
Battery used 94 % (RemPct), 0.2509 %/s while flying; about 5.3 min to 20 %. Lowest voltage 12.19 V.

| phase | share % | mean speed m/s | mean current A |
|---|---|---|---|
| climb | 12.8 | 2.69 | 31.52 |
| cruise | 41.0 | 8.42 | 30.85 |
| descend | 21.1 | 0.08 | 27.65 |
| hover | 22.9 | 0.05 | 28.76 |
| transition | 2.2 | 2.09 | 29.77 |

Climb 2.49 m/s, descent 1.49 m/s.

| leg | from m | to m | measured s | from rates s | config now |
|---|---|---|---|---|---|
| DESCEND_TO_CONFIRM_S | 40.0 | 15.0 | 16.2 | 16.8 | 0.0 |
| DESCEND_TO_RELEASE_S | 15.0 | 4.0 | 6.8 | 7.4 | 0.0 |
| CLIMB_AFTER_DROP_S | 4.0 | 40.0 | 25.0 | 14.5 | 0.0 |
| LAND_S | 40.0 | 0.3 | 39.1 | 26.6 | 0.0 |

GPS: min 10 sats, max HDOP 1.21.
Vibration: max 1.4, p95 0.1, clips 0.

### Paste into config.py (check first)

```
DRAIN_BASE = 0.251  # measured, RemPct (now 0.62)
DESCEND_TO_CONFIRM_S = 16.2  # measured (now 0.0)
DESCEND_TO_RELEASE_S = 6.8  # measured (now 0.0)
CLIMB_AFTER_DROP_S = 14.5  # from climb rate; measured 25.0 s includes the slow last metres flown while cruising (now 0.0)
LAND_S = 39.1  # measured (now 0.0)
SPEED = 9.8  # median cruise ground speed (now 15.0)
```

## 00000001.BIN

Airborne 394.8 s in 1 flight(s); cruise height 43.0 m.
Battery used 99 % (RemPct), 0.2508 %/s while flying; about 5.3 min to 20 %. Lowest voltage 12.19 V.

| phase | share % | mean speed m/s | mean current A |
|---|---|---|---|
| climb | 26.1 | 4.13 | 31.91 |
| cruise | 26.3 | 8.22 | 30.92 |
| descend | 37.0 | 0.1 | 27.59 |
| hover | 8.3 | 0.12 | 29.12 |
| transition | 2.3 | 1.94 | 29.21 |

Climb 2.32 m/s, descent 1.49 m/s.

| leg | from m | to m | measured s | from rates s | config now |
|---|---|---|---|---|---|
| DESCEND_TO_CONFIRM_S | 43.0 | 15.0 | 18.2 | 18.8 | 0.0 |
| DESCEND_TO_RELEASE_S | 15.0 | 4.0 | 6.8 | 7.4 | 0.0 |
| CLIMB_AFTER_DROP_S | 4.0 | 43.0 | 28.1 | 16.8 | 0.0 |
| LAND_S | 43.0 | 0.3 | 41.0 | 28.7 | 0.0 |

GPS: min 10 sats, max HDOP 1.21.
Vibration: max 1.4, p95 0.1, clips 0.

### Paste into config.py (check first)

```
DRAIN_BASE = 0.251  # measured, RemPct (now 0.62)
DESCEND_TO_CONFIRM_S = 18.2  # measured (now 0.0)
DESCEND_TO_RELEASE_S = 6.8  # measured (now 0.0)
CLIMB_AFTER_DROP_S = 16.8  # from climb rate; measured 28.1 s includes the slow last metres flown while cruising (now 0.0)
LAND_S = 41.0  # measured (now 0.0)
SPEED = 9.27  # median cruise ground speed (now 15.0)
```

