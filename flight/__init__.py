"""Flight layer -- the bottom of the stack: brain intent -> vehicle commands.

    brain (swarm.py) --move_toward/land/release--> LinkedWorld --> FlightController
                                                                   |-- FakeFlightController (software-in-the-loop)
                                                                   `-- MavlinkFlightController (ArduPilot SITL / real drones)

The brain code is identical in simulation and on real drones; only the world
it is handed changes. See fly.py.
"""
