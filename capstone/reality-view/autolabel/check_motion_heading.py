"""Stop noise must not create rotations; real turns must remain observable."""
import numpy as np

from track import motion_heading


def velocity(degrees, speed):
    angle = np.deg2rad(degrees)
    return np.cos(angle) * speed, np.sin(angle) * speed


def main():
    frames = np.arange(121)
    # Same direction before/after a stop; arbitrary many spins in near-zero noise.
    angle = np.full(len(frames), 90.)
    angle[20:100] = np.linspace(90., 90. + 360. * 7, 80)
    speed = np.full(len(frames), 4.); speed[20:100] = .001
    vx, vy = velocity(angle, speed)
    np.testing.assert_allclose(motion_heading(frames, vx, vy), np.pi / 2, atol=1e-12)
    # Zero velocity with alternating signs / floating noise also supplies no turns.
    vx[20:100] = np.tile([0., -1e-14, 1e-14, -0.], 20)
    vy[20:100] = np.tile([-1e-14, 0., 1e-14, 0.], 20)
    np.testing.assert_allclose(motion_heading(frames, vx, vy), np.pi / 2, atol=1e-12)
    for angle in (np.linspace(170., 190., 121), np.linspace(-40., 310., 121),
                  np.linspace(0., -270., 121)):
        vx, vy = velocity(angle, np.full(121, 4.))
        np.testing.assert_allclose(motion_heading(frames, vx, vy), np.deg2rad(angle), atol=1e-12)
    # A real low-speed turn between two reliable headings remains a gradual turn.
    angle = np.linspace(0., 90., 121); speed = np.full(121, 4.); speed[20:100] = .4
    vx, vy = velocity(angle, speed)
    np.testing.assert_allclose(motion_heading(frames, vx, vy), np.deg2rad(angle), atol=1e-12)
    vx, vy = velocity(np.full(121, -35.), np.full(121, .001))
    vx[60], vy[60] = velocity(-35., 3.)
    np.testing.assert_allclose(motion_heading(frames, vx, vy), np.deg2rad(-35.), atol=1e-12)
    try:
        motion_heading(frames, np.zeros(121), np.zeros(121))
    except ValueError:
        pass
    else:
        raise AssertionError('No reliable motion must use geometry, not a zero heading')
    print('PASS stop noise/winding invariance, signed zero, pi crossing, full turns, gradual turn, sparse reliable support, no-motion rejection')


if __name__ == '__main__':
    main()
