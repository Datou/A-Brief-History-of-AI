"""REJECTED candidate fsd_low_v1 (2026-12-17 evening).

This camera was chosen from the horizon row alone. It puts the ego car far too
large/low in the frame compared with the FSD screenshot and is superseded by
unified/fsd_chase.py (fsd_chase_fit_v2). Kept only to reproduce the rejected
attempt and its truth renders in out/check/reality-fsdview-20261217.

Original note: Primary FSD-look target camera, adopted 2026-12-17.

Working target: directly behind the ego vehicle, low enough that the horizon
sits about 28% from the top of a 640x360 frame, like the public FSD Reality
View screen photos. This is a viewpoint *approximation*, not a claim about
Tesla's unpublished virtual camera parameters.

Pose in our ego frame (x right, y forward, z up), OpenCV camera axes:
  camera centre = 7.5 m behind, 2.4 m above the ego ground origin
  optical axis = pitched 8 degrees downward, no yaw/roll
  horizontal FOV = 60 degrees, square pixels, 640x360
The numbers coincide with mini-reality-view's documented answer-key chase
camera (mrv/guide.py: CH_BACK=7.5, CH_UP=2.4, CH_PITCH_DEG=8, CH_HFOV_DEG=60).
They are the adopted target because they reproduce the public FSD screen's
horizon placement closely; they are not official Tesla values.

The older high chase camera (17.74 m behind, 9.94 m up, pitch 22.1 deg,
fov_y 52 deg) remains available in chase.py as the legacy view for reproducing
all reports written before 2026-12-17.
"""
import math

import numpy as np

PRESET = "fsd_low_v1"
BACK_M = 7.5
UP_M = 2.4
PITCH_DEG = 8.0
HFOV_DEG = 60.0
WIDTH, HEIGHT = 640, 360
# horizon row for this pinhole camera: cy - f*tan(pitch) = 102.1 px = 28.4% from top
HORIZON_FRACTION = (HEIGHT / 2 - (WIDTH / 2 / math.tan(math.radians(HFOV_DEG) / 2)) * math.tan(math.radians(PITCH_DEG))) / HEIGHT


def camera():
    """Return (camera->ego 4x4, K 3x3, spec dict), same interface as chase.camera()."""
    pitch = math.radians(PITCH_DEG)
    forward = np.array([0.0, math.cos(pitch), -math.sin(pitch)], np.float32)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    position = np.array([0.0, -BACK_M, UP_M], np.float32)
    c2e = np.eye(4, dtype=np.float32)
    c2e[:3, :3] = np.stack([right, down, forward], axis=1)
    c2e[:3, 3] = position
    focal = WIDTH / 2 / math.tan(math.radians(HFOV_DEG) / 2)
    K = np.array([[focal, 0.0, WIDTH / 2], [0.0, focal, HEIGHT / 2], [0.0, 0.0, 1.0]], np.float32)
    return c2e, K, dict(preset=PRESET, position_ego_m=position.tolist(),
                        back_m=BACK_M, up_m=UP_M, pitch_down_deg=PITCH_DEG,
                        hfov_deg=HFOV_DEG, fov_y=2 * math.degrees(math.atan(HEIGHT / 2 / focal)),
                        focal=focal, horizon_fraction=HORIZON_FRACTION,
                        width=WIDTH, height=HEIGHT,
                        source="approximation of public FSD Reality View screenshots; coincides with mini-reality-view answer-key chase")


if __name__ == "__main__":
    c2e, K, spec = camera()
    print(spec)
    print(c2e)
    print(K)
