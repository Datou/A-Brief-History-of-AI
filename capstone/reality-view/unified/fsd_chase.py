"""Primary FSD-look chase camera, fitted 2026-12-17 (v2, supersedes fsd_low_v1).

Fit against the public FSD Reality View screen photo after rectifying the screen.
Landmarks used (not horizon alone):
  * put our own simulated ego car into the frame and place it where the FSD
    screen shows its own car: screen bbox centre about (648, 449) on the
    1280x720 rectified reference, visible height about 112 px;
  * align the road direction/lane-line vanishing point to the FSD road lines:
    vanishing row ~190/720, at image centre (yaw 0), which is the horizon row
    for this pinhole camera.
The fitted camera, in our ego frame (x right, y forward, z up):
  back 17.74 m, height 5.53 m, pitch 10.0 deg down, focal 482 px at 640x360
  -> fov_y ≈ 40.96 deg, HFOV ≈ 67.16 deg, horizon row ≈ 95.0/360 (26.4%).
This is one of a 1-D family (distance left at the legacy value); it is a
viewpoint approximation, not an official Tesla calibration. The legacy view
(9.94 m up, 22.1 deg down, fov_y 52) is what the original 70-frame work used.
"""
import math

import numpy as np

PRESET = "fsd_chase_fit_v2"
BACK_M = 17.74
UP_M = 5.53
PITCH_DEG = 10.0
FOCAL_PX = 482.0
WIDTH, HEIGHT = 640, 360
FOV_Y_DEG = 2 * math.degrees(math.atan(HEIGHT / 2 / FOCAL_PX))
HFOV_DEG = 2 * math.degrees(math.atan(WIDTH / 2 / FOCAL_PX))
HORIZON_FRACTION = (HEIGHT / 2 - FOCAL_PX * math.tan(math.radians(PITCH_DEG))) / HEIGHT


def camera():
    pitch = math.radians(PITCH_DEG)
    forward = np.array([0.0, math.cos(pitch), -math.sin(pitch)], np.float32)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    c2e = np.eye(4, dtype=np.float32)
    c2e[:3, :3] = np.stack([right, down, forward], axis=1)
    c2e[:3, 3] = [0.0, -BACK_M, UP_M]
    K = np.array([[FOCAL_PX, 0.0, WIDTH / 2], [0.0, FOCAL_PX, HEIGHT / 2], [0.0, 0.0, 1.0]], np.float32)
    return c2e, K, dict(preset=PRESET, position_ego_m=[0.0, -BACK_M, UP_M], back_m=BACK_M, up_m=UP_M,
                        pitch_down_deg=PITCH_DEG, focal_px=FOCAL_PX, fov_y_deg=FOV_Y_DEG, hfov_deg=HFOV_DEG,
                        horizon_fraction=HORIZON_FRACTION, width=WIDTH, height=HEIGHT,
                        source="fit to public FSD Reality View screenshot using ego-car position/size and road vanishing angle")


if __name__ == "__main__":
    c2e, K, spec = camera()
    print(spec)
    print(c2e)
    print(K)
