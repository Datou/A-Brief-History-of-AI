"""Behavioral checks: shared updates, geometric bounds, ownership and split isolation."""
import copy
import argparse
import tempfile
from pathlib import Path

import torch

from data import REVISION, assign, atomic_save, ground_texture, load_episode, reconstruction_tracks
from model import Reconstructor, world
from train import load_manifest, verify_sensors


def example():
    return {'xyz': torch.tensor([[0., 0., 0.], [.2, 0., 0.], [.5, 0., .5], [-.5, 0., .5], [1., 0., .5], [2., 0., .5]]),
            'rgb': torch.full((6, 3), .3), 'group': torch.tensor([0, 1, 2, 2, 3, 4]),
            'kind': torch.tensor([0, 1, 2, 3, 4]), 'dims': torch.tensor([[6., 6., 1.]] * 5),
            'seen': torch.ones(6), 'spacing': torch.full((6,), .1),
            'neighbors': torch.arange(6)[:, None].expand(6, 8),
            'transform': torch.eye(4).repeat(5, 1, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clip')
    ap.add_argument('--frame', type=int, default=50)
    ap.add_argument('--render-check', action='store_true')
    ap.add_argument('--motion-consistency',action='store_true')
    args = ap.parse_args()
    import numpy as np
    overlapping = [{'id': i, 'frames': [0], 'x': [float(i) * .3], 'y': [0.], 'yaw': [0.],
                    'l': 4., 'w': 2., 'h': 2.5} for i in range(2)]
    ownership = assign(np.array([[0., 0., 2.], [.3, 0., 2.], [8., 8., 0.]]), overlapping, 0)
    assert ownership.tolist() == [0, 1, -1], 'Overlapping vehicle points must not become static context'
    roof = dict(overlapping[0], h=2.249)
    bus = dict(overlapping[0], l=8., w=2.5)
    person = dict(overlapping[1], x=[1.5], l=.5, w=.5)
    assert assign(np.array([[1.7, 0., 1.5]]), [bus, person], 0)[0] == 1, 'Large boxes must not steal nearby person points'
    assert assign(np.array([[0., 0., 2.49]]), [roof], 0)[0] == 0, 'Observed roof must not leak into background'
    parked = dict(overlapping[0], cls='vehicle', id=12, moving=False, nobs=12,
                  observed_frames=list(range(12)), frames=list(range(12)),
                  x=[0.]*12, y=[0.]*12, yaw=[0.]*12, speed=[0.]*12)
    weak = dict(parked, id=13, nobs=2, x=[20.]*12)
    pole = dict(parked, id=14, w=.2, l=.2, x=[40.]*12)
    labels = {'tracks': [parked, weak, pole]}
    assert not reconstruction_tracks(labels)
    assert [t['id'] for t in reconstruction_tracks(labels, True)] == [12]
    print('PASS: stable stationary actors enter shared reconstruction; weak/pole tracks stay context')
    torch.manual_seed(4)
    episode = example()
    model = Reconstructor(width=16, queries=8)
    # Updating one observation must change a second instance through the SAME network.
    other = copy.deepcopy(episode)
    other['rgb'] += .1
    before = model(other)['colors'].detach().clone()
    before_shape = model(other)['means'].detach().clone()
    opt = torch.optim.Adam(model.parameters(), lr=.01)
    for _ in range(3):
        result = model(episode)
        vehicle = episode['kind'][result['group']] == 2
        objective = ((result['colors'][vehicle] - .7).square().mean()
                     + (result['means'][vehicle] - .2).square().mean())
        opt.zero_grad(); objective.backward(); opt.step()
    result = model(other)
    assert not torch.allclose(result['colors'][2:4], before[2:4])
    assert not torch.allclose(result['means'][2:4], before_shape[2:4])
    # User extended the trainable actor scope to motorcycles/people. Context stays fixed;
    # the two rare classes now MUST respond to the shared residual decoder.
    with torch.no_grad():
        model.ground[-1].bias.fill_(20)
        model.vehicle[-1].bias.fill_(20)
    result = model(episode)
    for name, expected in (('means', episode['xyz']), ('colors', episode['rgb'])):
        assert torch.equal(result[name][[0]], expected[[0]])
        assert not torch.equal(result[name][[4, 5]], expected[[4, 5]])
    assert abs(float(result['means'][1, 2].detach())) <= .020001
    assert abs(float(result['scales'][1, 2].detach()) - .005) < 1e-7
    assert result['prior'][:6].sum() == 0 and result['prior'][6:].all()
    assert (episode['kind'][result['group'][result['prior']]] == 2).all(), 'Never impose car query templates on VRUs'
    # Local -> scene transform must rotate covariance orientation AND centers.
    g = model(episode, baseline=True)
    T = episode['transform'].clone()
    T[2, :2, :2] = torch.tensor([[0., -1.], [1., 0.]])
    T[2, 0, 3] = 3.
    means, quats = world(g, T)
    assert torch.allclose(means[2], torch.tensor([3., .5, .5]), atol=1e-6)
    assert torch.allclose(quats[2, [0, 3]], torch.tensor([2 ** -.5, 2 ** -.5]), atol=1e-6)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'checkpoint.pt'
        atomic_save({'model': model.state_dict()}, path)
        restored = Reconstructor(width=16, queries=8)
        restored.load_state_dict(torch.load(path, weights_only=True)['model'])
        assert torch.equal(model(episode)['means'], restored(episode)['means'])
        atomic_save(episode, Path(tmp) / 'episode.pt.gz')
        assert torch.equal(load_episode(Path(tmp) / 'episode.pt.gz')['xyz'], episode['xyz'])
        from derived_cache import read as read_derived, write as write_derived
        source=Path(tmp)/'source.pt'
        directory=Path(tmp)/'derived'
        atomic_save(episode,source)
        write_derived(episode,source,False,directory)
        assert torch.equal(read_derived(source,False,directory)['xyz'],episode['xyz'])
        assert read_derived(source,True,directory) is None, 'Geometry modes must not share stale caches'
        changed=copy.deepcopy(episode);changed['xyz']+=.25
        atomic_save(changed,source)
        assert read_derived(source,False,directory) is None, 'Changed source bytes must invalidate derived cache'
        import json
        manifest = Path(tmp) / 'manifest.json'
        manifest.write_text(json.dumps({'revision': REVISION, 'episodes': [
            {'clip': 'tr-a', 'path': 'a'}, {'clip': 'tr-b', 'path': 'b'},
            {'clip': 'te-unseen', 'path': 'test'}]}))
        train, val, test = load_manifest(manifest, {'tr-b'})
        assert [x['clip'] for x in train] == ['tr-a']
        assert [x['clip'] for x in val] == ['tr-b']
        assert [x['clip'] for x in test] == ['te-unseen']
    print('PASS: shared actor updates, fixed context, VRUs without car templates, road bounds, rigid transform, checkpoint, split isolation')
    from unittest.mock import patch
    from PIL import Image
    class TinyClip:
        calib = [{'w': 8, 'h': 8}]
        def image_path(self, frame, cam): return 'source.png'
    c2w = np.array([[1.,0.,0.,0.], [0.,0.,1.,0.], [0.,-1.,0.,1.5], [0.,0.,0.,1.]])
    ground_points = np.array([[0.,3.,0.]])
    occluding = np.array([[0.,3.,0.], [0.,1.5,.75]])
    K = np.array([[4.,0.,4.], [0.,4.,4.], [0.,0.,1.]])
    with patch.object(Image, 'open', return_value=Image.new('RGB', (8,8), 'red')):
        open_ground, _ = ground_texture(TinyClip(), 0, ground_points, np.array([-1]),
                                        [np.linalg.inv(c2w)], K, lambda xy: np.zeros(len(xy)))
        hidden_ground, _ = ground_texture(TinyClip(), 0, occluding, np.array([-1,0]),
                                          [np.linalg.inv(c2w)], K, lambda xy: np.zeros(len(xy)))
    assert len(open_ground) > 0 and len(hidden_ground) == 0
    print('PASS: foreground source actors block ground texture even when absent in the target')
    from data import actor_texture
    xx,yy=np.meshgrid(np.arange(2,6)+.5,np.arange(3,5)+.5)
    actor_points=np.stack([(xx.ravel()-4)/4,(yy.ravel()-4)/4,np.full(8,2.)],-1)
    actor_original=actor_points.copy()
    native_K=np.array([[8.,0.,4.],[0.,8.,4.],[0.,0.,1.]])
    with patch.object(Image,'open',return_value=Image.new('RGB',(8,8),'red')):
        texels,colors,owners=actor_texture(TinyClip(),0,actor_points,np.zeros(8,int),[np.eye(4)],native_K)
        hidden,_,_=actor_texture(TinyClip(),0,np.concatenate([actor_points,actor_points*.5]),
                                 np.r_[np.zeros(8,int),np.full(8,-1)], [np.eye(4)],native_K)
    assert len(texels)>=8 and np.all(owners==0) and np.all(colors[:,0]==1)
    assert not len(hidden), 'Hidden actor RGB was lifted through foreground context'
    assert np.array_equal(actor_points,actor_original), 'Texture interpolation mutated measured geometry'
    print('PASS: dense actor texture obeys first-return occlusion and preserves measured input')
    from surfaces import surface_parameters
    surface = example()
    xx, yy = np.meshgrid(np.linspace(-.2, .2, 3), np.linspace(-.2, .2, 3))
    plane = np.stack([xx.ravel(), yy.ravel(), np.zeros(9)], -1)
    surface['xyz'] = torch.tensor(plane, dtype=torch.float32)
    surface['group'] = torch.full((9,), 2)
    surface['spacing'] = torch.full((9,), .1)
    surface['neighbors'] = torch.arange(8)[None].expand(9, -1)
    scales, quats, planar = surface_parameters(surface)
    assert planar.all() and (scales[:, 0] < scales[:, 1]).all()
    from scipy.spatial.transform import Rotation
    normals = Rotation.from_quat(quats.numpy()[:, [1,2,3,0]]).as_matrix()[:, :, 0]
    assert np.allclose(np.abs(normals[:, 2]), 1., atol=1e-6)
    # A plane normal cannot depend on its world translation.
    surface['xyz'] += torch.tensor([20., -30., 5.])
    shifted, _, _ = surface_parameters(surface)
    assert torch.allclose(scales, shifted, atol=1e-5)
    print('PASS: surface normal/covariance alignment and translation invariance')
    from source_profiles import retain_multiframe_people
    full = example()
    full.update(clip='fixture',frame=3,source_frames=[1,2,4,5],label_hash='l',index_hash='i',sensor_signature='s',
                track_ids=[None,None,20,30,40],targets=[{'kind':torch.tensor([[4,2,1]])}])
    single=copy.deepcopy(full)
    single['xyz'][5]=torch.tensor([5.,5.,5.])
    single['xyz'][2]=torch.tensor([9.,9.,9.])
    merged=retain_multiframe_people(single,full)
    assert torch.equal(merged['xyz'][merged['group']==4],full['xyz'][full['group']==4])
    assert torch.equal(merged['xyz'][merged['group']==2],single['xyz'][single['group']==2])
    assert not merged['articulated_single']
    bad=copy.deepcopy(full);bad['source_frames']=[0,1,2,4]
    try:
        retain_multiframe_people(single,bad)
        raise AssertionError('Mismatched source profiles were accepted')
    except ValueError:
        pass
    print('PASS: retained multiframe person geometry, new vehicle geometry, source profile mismatch rejection')
    from source_profiles import freeze_targets
    candidate=copy.deepcopy(full)
    for ep in (candidate,full):
        ep['targets'][0].update(rgb=torch.ones(1,3,3,dtype=torch.uint8),depth=torch.ones(1,3),view=torch.eye(4))
    candidate['targets'][0]['kind'].zero_();candidate['xyz']+=1
    frozen=freeze_targets(candidate,full)
    assert torch.equal(frozen['targets'][0]['kind'],full['targets'][0]['kind'])
    assert frozen['xyz'] is candidate['xyz'] and candidate['targets'][0]['kind'].sum()==0
    candidate['targets'][0]['rgb'][0,0,0]=0
    try:
        freeze_targets(candidate,full)
        raise AssertionError('Changed target RGB accepted as a source-only comparison')
    except ValueError:
        pass
    print('PASS: source-only comparisons freeze supervision without altering inputs; changed target sensors rejected')
    from unittest.mock import patch
    with patch('train.Clip', return_value=None), patch('train.sensor_signature', return_value='changed'):
        try:
            verify_sensors({'fixture':'original'})
            raise AssertionError('Changed sensors escaped final snapshot validation')
        except ValueError:
            pass
    print('PASS: changed sensor files reject the evaluation snapshot')
    # Footprints use source cameras/poses, never the target view or target actor pose.
    import json
    from resolution import source_footprint
    footprint_scene=example()
    footprint_scene.update(clip='fixture',source_frames=[0,1],include_stationary=True,
                           track_ids=[None,None,20,30,40],K=torch.diag(torch.tensor([100.,100.,1.])))
    tracks=[{'id':i,'frames':[0,1,2],'x':[10.,10.,20.],'y':[0.,0.,0.],
             'yaw':[0.,0.,0.]} for i in (20,30,40)]
    labels={'poses':[[0.,0.,0.],[0.,0.,0.],[0.,0.,0.]]}
    class FootprintClip:
        calib=[{'c2e':[[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.]]}]
    with patch('resolution.Clip',return_value=FootprintClip()), \
            patch('resolution.reconstruction_tracks',return_value=tracks), \
            patch.object(Path,'read_text',side_effect=lambda **kwargs:json.dumps(labels)):
        cap=source_footprint(footprint_scene)
        context_cap=source_footprint(footprint_scene,context_pixels=2.)
        labels['poses'][2]=[100.,100.,1.]
        for track in tracks:track['x'][2]=1000.
        footprint_scene['transform']+=100
        assert torch.equal(cap,source_footprint(footprint_scene)), 'Target pose leaked into source footprint'
        assert torch.equal(context_cap,source_footprint(footprint_scene,context_pixels=2.))
    actor=footprint_scene['kind'][footprint_scene['group']]>=2
    assert torch.isinf(cap[~actor]).all() and torch.isfinite(cap[actor]).all()
    context=footprint_scene['kind'][footprint_scene['group']]==0
    assert torch.isfinite(context_cap[context]).all()
    assert torch.equal(cap[actor],context_cap[actor]), 'Background cap changed actor footprint'
    assert torch.isinf(context_cap[footprint_scene['group']==1]).all(), 'Background cap changed road support'
    capped=example();capped['scale_cap']=torch.where(actor,.01,float('inf'))
    for baseline in (True,False):
        result=model(capped,baseline=baseline)
        assert (result['scales'][:6][actor]<=.015001).all()
        assert torch.equal(result['scales'][0],torch.full((3,),.1)), 'Context changed by actor cap'
    print('PASS: source pixel footprint ignores target pose; actor scale cap preserves context')
    try:
        from train import read_episode
        read_episode({'path':'unused'},context_pixels=2.)
        raise AssertionError('Context footprint silently ignored without actor footprint mode')
    except ValueError:
        pass
    for invalid in (-1.,float('nan'),float('inf')):
        try:
            source_footprint(footprint_scene,context_pixels=invalid)
            raise AssertionError('Invalid context footprint accepted')
        except ValueError:
            pass
    if args.render_check:
        from model import render, to_device
        sky_scene = example()
        sky_scene.update(width=16, height=12, K=torch.tensor([[10., 0., 8.], [0., 10., 6.], [0., 0., 1.]]),
                         sky_rgb=torch.tensor([.7, .8, .9]))
        sky_scene['xyz'][:, 2] = -10.  # All geometry is behind the camera.
        sky_scene = to_device(sky_scene, 'cuda')
        g = model.cuda()(sky_scene, baseline=True)
        rgb, _, alpha, own = render(g, sky_scene, {'view': torch.eye(4, device='cuda')})
        assert torch.allclose(rgb, sky_scene['sky_rgb'].expand_as(rgb), atol=1e-6)
        assert alpha.max() == 0 and own.max() == 0, 'Sky must not count as surface/vehicle coverage'
        print('PASS: empty upward rays use source sky; sky gives zero geometry/actor support')
    if args.clip:
        from unittest.mock import patch
        import numpy as np
        from PIL import Image
        from data import Clip, make_episode
        clip = Clip(args.clip)
        target_paths = {str(Path(clip.image_path(args.frame, k)).resolve()) for k in range(len(clip.calib))}
        original_points, original_open = Clip.points, Image.open
        clean = make_episode(args.clip, args.frame, include_stationary=True, actor_textures=True,motion_consistency=args.motion_consistency)
        def changed_points(instance, frame):
            p = original_points(instance, frame)
            if frame == args.frame:
                p = p.copy(); p[:, 0] += 2.
            return p
        def changed_image(path, *a, **kw):
            image = original_open(path, *a, **kw)
            if str(Path(path).resolve()) in target_paths:
                return Image.fromarray(255 - np.asarray(image.convert('RGB')))
            return image
        with patch.object(Clip, 'points', changed_points), patch.object(Image, 'open', changed_image):
            changed = make_episode(args.clip, args.frame, include_stationary=True, actor_textures=True,motion_consistency=args.motion_consistency)
        for key in ('xyz', 'rgb', 'seen', 'spacing', 'group', 'kind', 'dims', 'neighbors', 'transform', 'sky_rgb'):
            assert torch.equal(clean[key], changed[key]), f'Target leaked into {key}'
        if args.motion_consistency:
            for key in ('actor_source_transform','actor_source_alive'):
                assert torch.equal(clean[key],changed[key]),f'Target leaked into {key}'
            assert clean['motion_diagnostics']==changed['motion_diagnostics']
        assert not torch.equal(clean['targets'][0]['rgb'], changed['targets'][0]['rgb'])
        assert not torch.equal(clean['targets'][0]['depth'], changed['targets'][0]['depth'])
        print('PASS: replacing real target RGB and LiDAR leaves ALL source model inputs unchanged')


if __name__ == '__main__':
    main()
