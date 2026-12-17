"""View bank for the interactive FSD Reality View target.

FSD lets the user drag/turn the rendered view around the car.  A single chase
camera is therefore only the default anchor, not the whole target domain.
We keep the fitted default pose fsd_chase_fit_v2 and add an orbit family:
rotate the whole fitted camera rig around the ego vertical axis while keeping
radius, height, pitch and focal length.  yaw=0 is the fitted rear chase view;
yaw=+/-90 are side views (the kind shown in the second public screenshot).

The exact numeric pose behind a public screenshot is not recoverable from one
small photo, so orbit labels are geometric working coordinates, not claims
about Tesla's internal controls.  Use the same convention for train/val.
"""
import math

import numpy as np

from fsd_chase import BACK_M, UP_M, PITCH_DEG, FOCAL_PX, WIDTH, HEIGHT, camera as base_camera


def _rotate_z(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]], np.float32)


def orbit_camera(yaw_deg=0.0, back_m=BACK_M, up_m=UP_M, pitch_deg=PITCH_DEG,
                 focal_px=FOCAL_PX, width=WIDTH, height=HEIGHT):
    """Rotate the fitted camera rig around ego z by yaw_deg.

    yaw>0 puts the camera on the ego +x (right) side looking back left;
    yaw<0 puts it on the -x (left) side.  yaw=0 exactly equals fsd_chase.camera().
    Returns (c2e 4x4, K 3x3, spec).
    """
    if yaw_deg == 0.0 and (back_m, up_m, pitch_deg, focal_px, width, height) == (BACK_M, UP_M, PITCH_DEG, FOCAL_PX, WIDTH, HEIGHT):
        return base_camera()
    c2e0, K0, base_spec = base_camera()
    pitch = math.radians(pitch_deg)
    forward = np.array([0.0, math.cos(pitch), -math.sin(pitch)], np.float32)
    right = np.cross(forward, [0.0, 0.0, 1.0]); right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    c2e = np.eye(4, dtype=np.float32)
    c2e[:3, :3] = np.stack([right, down, forward], axis=1)
    c2e[:3, 3] = [0.0, -back_m, up_m]
    R = _rotate_z(math.radians(yaw_deg))
    c2e[:3, :3] = R @ c2e[:3, :3]
    c2e[:3, 3] = R @ c2e[:3, 3]
    K = np.array([[focal_px, 0., width / 2], [0., focal_px, height / 2], [0., 0., 1.]], np.float32)
    spec = dict(base_spec)
    spec.update(preset="fsd_orbit_v1", yaw_deg=float(yaw_deg), orbit_radius_m=float(math.hypot(back_m, 0.0)),
                back_m=back_m, up_m=up_m, pitch_down_deg=pitch_deg, focal_px=focal_px,
                fov_y_deg=2 * math.degrees(math.atan(height / 2 / focal_px)),
                hfov_deg=2 * math.degrees(math.atan(width / 2 / focal_px)),
                note="rotate fitted chase rig around ego z; yaw0 is fsd_chase_fit_v2")
    return c2e, K, spec


# A working orbit grid for validation / future training augmentation.
# Not all of these are claimed to be literal FSD drag stops.
YAW_ANCHORS = (-120.0, -90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0, 120.0, 180.0)

# Clearance-aware rotated-view candidate (user requirement: no building may
# occlude the ego car).  A fixed 17.74m-radius low orbit drives into roadside
# buildings on some sides.  Pulling the horizontal orbit radius in to 9m and
# widening the lens to focal 300px keeps our own car fully visible for the
# problematic city yaw+90 example (verified in truth-with-ego; see
# out/check/reality-orbit-clear-20261217).  This is a candidate generator, not
# a universal guarantee: every rendered view must still pass an ego-visibility
# check (no building/pole/traffic covering the car, bbox not clipped).
CLEAR_BACK_M = 9.0
CLEAR_FOCAL_PX = 300.0


def clearance_orbit_camera(yaw_deg=0.0):
    """Closer rotated-view candidate; use only after ego-visibility validation.

    Not equal to the default anchor at yaw=0: it is for the drag/rotated part
    of the target distribution where the 17.74m circle is blocked.
    """
    return orbit_camera(yaw_deg, back_m=CLEAR_BACK_M, up_m=UP_M, pitch_deg=PITCH_DEG,
                        focal_px=CLEAR_FOCAL_PX, width=WIDTH, height=HEIGHT)


if __name__ == "__main__":
    for yaw in YAW_ANCHORS:
        c2e, K, spec = orbit_camera(yaw)
        print(f"yaw={yaw:+.0f} pos={np.round(c2e[:3, 3], 3).tolist()} forward={np.round(c2e[:3, 2], 3).tolist()}")
