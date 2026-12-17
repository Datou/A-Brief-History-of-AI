"""Regression checks for class flicker and adjacent people; no simulator labels."""
import numpy as np
import copy

from completion import extend_supported
from track import absorb_parts, associate, refine, to_world


def observation(cls, x, y, evidence='semantic', length=.6):
    return dict(cls=cls, x=x, y=y, yaw=0., l=length, w=.55, h=1.7,
                npts=80, class_evidence=evidence)


def main():
    frames = []
    for f in range(20):
        # One rider changes semantic class with viewpoint; a nearby pedestrian
        # is always present. Both remain independent physical trajectories.
        rider = observation('motorcycle' if 6 <= f < 10 else 'pedestrian', f * .3, 0.,
                            'low-chassis' if 6 <= f < 10 else 'semantic', 1.8 if 6 <= f < 10 else .7)
        person = observation('pedestrian', f * .08, 2., 'upright-body')
        frames.append([person, rider] if f % 2 else [rider, person])
    poses = np.zeros((20, 3))
    tracks = associate(to_world(frames, poses), .1)
    assert len(tracks) == 2
    by_class = {t['cls']: t for t in tracks}
    assert set(by_class) == {'motorcycle', 'pedestrian'}
    assert all(len(t['obs']) == 20 for t in tracks)
    fitted = refine(tracks, poses, 20, .1, .4)
    by_class = {t['cls']: t for t in fitted}
    assert by_class['motorcycle']['l'] >= 1.6
    assert by_class['pedestrian']['l'] <= .9
    assert by_class['motorcycle']['observed_frames'] == list(range(20))
    # Birth starts with zero misses so next prediction is one tick ahead.
    born = associate(to_world([[observation('pedestrian', f * .1, 0.)] for f in range(3)], np.zeros((3, 3))), .1)
    assert len(born) == 1 and born[0]['miss'] == 0
    flicker = []
    for f in range(20):
        ambiguous = 5 <= f < 9
        o = observation('motorcycle' if ambiguous else 'vehicle', f * .2, 0., length=1.2 if ambiguous else 4.)
        o['w'] = .5 if ambiguous else 1.8
        flicker.append([o])
    cars = associate(to_world(flicker, poses), .1)
    assert len(cars) == 1 and cars[0]['cls'] == 'vehicle' and len(cars[0]['obs']) == 20
    # A confidently observed car must not capture a person who appears during
    # a brief car occlusion, even if the raw visible centroids are nearby.
    conflict = []
    for f in range(20):
        fr = []
        if f < 8 or f > 11:
            car = observation('vehicle', f * .1, 0., length=4.); car['w'] = 1.8
            fr.append(car)
        if f >= 8: fr.append(observation('pedestrian', f * .1, .8, 'upright-body'))
        conflict.append(fr)
    tracks = associate(to_world(conflict, poses), .1)
    assert len(tracks) == 2 and sorted(t['cls'] for t in tracks) == ['pedestrian', 'vehicle']

    def track(tid, cls, y):
        return dict(id=tid, cls=cls, nobs=10, frames=list(range(10)), observed_frames=list(range(10)),
                    x=[0.] * 10, y=[y] * 10, yaw=[0.] * 10, speed=[0.] * 10,
                    moving=False, l=4. if cls == 'vehicle' else 1.6, w=2. if cls == 'vehicle' else .6, h=1.5)
    parent, part, rider = track(0, 'vehicle', 0.), track(1, 'motorcycle', .2), track(2, 'motorcycle', 2.5)
    merged = absorb_parts([parent, part, rider])
    assert [t['id'] for t in merged] == [0, 2] and merged[0]['absorbed_parts'] == [1]
    parent, part = track(0, 'vehicle', 0.), track(1, 'motorcycle', .2)
    measured = {1: [dict(frame=f, wx=1.6, wy=.2, wyaw=0., l=1.4, w=.4) for f in range(10)]}
    merged = absorb_parts([parent, part], measured)
    assert len(merged) == 1 and merged[0]['l'] >= 4.6 - 1e-6

    grazing = []
    for f in range(10):
        o = observation('vehicle', -6.7, 20., length=.5)
        o.update(w=1.4, yaw=np.pi / 2)
        grazing.append([o])
    fitted = refine(associate(to_world(grazing, np.zeros((10, 3))), .1), np.zeros((10, 3)), 10, .1, .4)
    assert len(fitted) == 1 and np.max(np.abs(np.array(fitted[0]['x']) + 6.7)) < .01
    sparse = []
    for f in range(10):
        o = observation('vehicle', 1.55, 23.3, length=1.49)
        o.update(w=.3, yaw=1.18, npts=21)
        sparse.append([o])
    fitted = refine(associate(to_world(sparse, np.zeros((10, 3))), .1), np.zeros((10, 3)), 10, .1, .4)
    assert fitted[0]['weak_geometry_frames'] == list(range(10))
    assert np.max(np.abs(np.array(fitted[0]['x']) - 1.55)) < .01
    assert np.max(np.abs(np.array(fitted[0]['y']) - 23.3)) < .01

    source = track(0, 'vehicle', 0.)
    source.update(nobs=8, frames=list(range(2, 10)), observed_frames=list(range(2, 10)))
    for key in ('x', 'y', 'yaw', 'speed'): source[key] = source[key][:8]
    class Sensor:
        n, hz = 12, 5
        def points(self, frame):
            x, y = np.meshgrid(np.linspace(-.5, .5, 6), np.linspace(-.3, .3, 5))
            return np.stack([x.ravel(), y.ravel(), np.ones(30), np.full(30, 10.)], 1)
    class Empty(Sensor):
        def points(self, frame): return np.zeros((0, 4))
    extrapolated = extend_supported([copy.deepcopy(source)], Sensor(), np.zeros((12, 3)), .4)[0]
    assert extrapolated['frames'] == list(range(12))
    assert extrapolated['point_supported_frames'] == [0, 1, 10, 11]
    assert extrapolated['observed_frames'] == list(range(2, 10))
    assert extend_supported([copy.deepcopy(source)], Empty(), np.zeros((12, 3)), .4)[0]['frames'] == list(range(2, 10))
    occupied = track(9, 'vehicle', 0.)
    occupied['frames'] = list(range(12))
    for key in ('x', 'y', 'yaw', 'speed'): occupied[key] += [0., 0.]
    guarded = extend_supported([copy.deepcopy(source), occupied], Sensor(), np.zeros((12, 3)), .4)
    assert guarded[0]['frames'] == list(range(2, 10))
    print('Class flicker, nearby pedestrian, parts ownership, LiDAR-only completion/free-space/occupancy guards: PASS')


if __name__ == '__main__': main()
