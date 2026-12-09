"""Field-test tools: turn a day at the test ground into numbers for config.py.

    python -m fieldtest.calibrate_camera  images/ or video.mp4  -> CAM_HFOV_DEG, distortion
    python -m fieldtest.geotag_score      markers.csv geotags.csv -> geotag error, bias, r95 check
    python -m fieldtest.drop_score        drops.csv                -> kit error, NIDAR points, KIT_DRAG_CD fit
    python -m fieldtest.flight_log        00000001.BIN / .tlog     -> battery drain, climb/descent times
    python -m fieldtest.range_test        send / recv / radio      -> link loss vs distance

See fieldtest/README.md for the test-day procedure.
"""
