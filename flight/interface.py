"""The contract every flight controller implements.

Positions are arena metres (x east, y south); altitudes are metres above the
pad. The brain never talks MAVLink directly -- only this interface -- so the
same mission code drives the fake controller in tests and ArduPilot in the
field.
"""

from dataclasses import dataclass


@dataclass
class Telemetry:
    x: float
    y: float
    alt: float
    battery: float        # percent remaining, 0-100
    armed: bool
    mode: str             # e.g. GUIDED, RTL, LAND
    landed: bool


class FlightController:
    def drone_ids(self):
        raise NotImplementedError

    def arm_and_takeoff(self, drone_id, alt):
        raise NotImplementedError

    def goto(self, drone_id, x, y, alt):
        """Fly to a position (guided mode). Non-blocking."""
        raise NotImplementedError

    def rtl(self, drone_id):
        raise NotImplementedError

    def land(self, drone_id):
        """Land where it is (also used as the emergency action)."""
        raise NotImplementedError

    def release_payload(self, drone_id):
        """Drop one kit (servo/magazine actuation)."""
        raise NotImplementedError

    def telemetry(self, drone_id) -> Telemetry:
        raise NotImplementedError

    def poll(self):
        """Pump incoming messages / advance time. Called once per tick."""
        pass

    def close(self):
        pass
