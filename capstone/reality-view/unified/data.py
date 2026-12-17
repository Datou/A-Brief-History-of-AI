"""Sensor-only source/target episodes. No simulator identities, meshes or teacher renders.

Source frames supply all initial geometry and color. Target frames supply losses only.
Actor points are object-local; ground tiles and fixed context are in the clip frame.
"""
import argparse
import gzip
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'teacher'))
from scene import ego_to_w0, ground_height_map, intrinsics  # noqa: E402
from clip import Clip  # noqa: E402
from track import link_tracks, moving_tracks  # noqa: E402

REVISION = 'unified-sensors-v5'
# 0=fixed context, 1=ground, 2=vehicle, 3=motorcycle, 4=pedestrian.
CLASSES = {'vehicle': 2, 'motorcycle': 3, 'pedestrian': 4}


def reconstruction_tracks(labels, include_stationary=False):
    moving = moving_tracks(labels, promote_short=True, class_aware=True)
    if not include_stationary:
        return moving
    accepted = {t['id'] for t in moving}
    result = list(moving)
    for t in link_tracks(labels['tracks']):
        if t['id'] in accepted or t['cls'] not in CLASSES:
            continue
        cls = t['cls']
        n = t.get('nobs', len(t.get('observed_frames', [])))
        # A stationary traffic actor is still an actor. Require repeated detections
        # and plausible measured extents; never use a simulator asset identity.
        minimum = 6 if cls == 'vehicle' else 3
        lower = (.55, 1., 1.8) if cls == 'vehicle' else (.6, .2, .2)
        if n >= minimum and lower[0] <= t['h'] <= 4.5 and t['w'] >= lower[1] and t['l'] >= lower[2]:
            result.append(t)
    return result


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sensor_signature(clip):
    """Lightweight invalidation for immutable local sensor files; labels/index use SHA256."""
    paths = [Path(clip.dir) / 'ranges.bin']
    paths += [Path(clip.image_path(f, k)) for f in range(clip.n) for k in range(len(clip.calib))]
    info = [(str(p.relative_to(clip.dir)), p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
    return hashlib.sha256(json.dumps(info).encode()).hexdigest()


def atomic_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    if path.name.endswith('.gz'):
        with gzip.open(tmp, 'wb', compresslevel=1) as stream:
            torch.save(value, stream)
    else:
        torch.save(value, tmp)
    os.replace(tmp, path)


def load_episode(path):
    if str(path).endswith('.gz'):
        with gzip.open(path, 'rb') as stream:
            # torch's zip reader seeks backwards; seeking the gzip stream repeatedly
            # decompresses it. One buffered read keeps identical bytes/tensors.
            return torch.load(io.BytesIO(stream.read()), weights_only=False, map_location='cpu')
    return torch.load(path, weights_only=False, map_location='cpu')


def track_at(track, frame):
    k = np.searchsorted(track['frames'], frame)
    if k >= len(track['frames']) or track['frames'][k] != frame:
        return None
    return np.array([track['x'][k], track['y'][k], track['yaw'][k]], np.float32)


def assign(points, tracks, frame):
    """Overlapping actor interiors remain dynamic, never static ghost geometry.

    Each point gets the closest metric actor center. Size-normalized distances let
    a long bus steal an adjacent person's points just because its box is larger.
    This resolves ownership,
    not duplicate track identities; imperfect tracks can still fragment one vehicle.
    """
    owner = np.full(len(points), -1, np.int64)
    best = np.full(len(points), np.inf)
    for i, t in enumerate(tracks):
        # A confirmed split body keeps the UNION of the original memberships.
        # Suppressing one box would silently throw away its wheels/body points.
        distance = np.full(len(points), np.inf)
        for member in t.get('source_members', [t]):
            pose = track_at(member, frame)
            if pose is None:
                continue
            c, s = np.cos(pose[2]), np.sin(pose[2])
            dx, dy = points[:, 0] - pose[0], points[:, 1] - pose[1]
            u, v = c * dx + s * dy, -s * dx + c * dy
            inside = ((np.abs(u) < member['l'] / 2 + .12) & (np.abs(v) < member['w'] / 2 + .12)
                      & (points[:, 2] > .12) & (points[:, 2] < member['h'] + .3))
            distance = np.minimum(distance,np.where(inside,u**2+v**2,np.inf))
        take = distance < best
        owner[take] = i
        best[take] = distance[take]
    return owner


def source_sky(clip, frames):
    """Dominant flat upper-band color, from SOURCE cameras only; flat-sky bootstrap.

    This is not a general sky segmentation model. Return support fraction for review.
    """
    samples = []
    for frame in frames:
        for cam in range(len(clip.calib)):
            rgb = np.asarray(Image.open(clip.image_path(frame, cam)).convert('RGB')).astype(np.float32) / 255.
            top = rgb[:max(3, rgb.shape[0] // 5)]
            gradient = np.abs(top[1:, 1:] - top[:-1, :-1]).max(-1)
            samples.append(top[1:, 1:][gradient < .01])
    values = np.concatenate(samples)
    if not len(values):
        raise ValueError('No source sky color candidates')
    quantized = (values * 31).astype(int)
    key = quantized[:, 0] * 1024 + quantized[:, 1] * 32 + quantized[:, 2]
    codes, counts = np.unique(key, return_counts=True)
    selected = key == codes[counts.argmax()]
    return np.median(values[selected], axis=0).astype(np.float32), float(selected.mean())


def project(points, view, K, width, height):
    pc = points @ view[:3, :3].T + view[:3, 3]
    z = pc[:, 2]
    uv = pc[:, :2] / np.maximum(z[:, None], .01) @ K[:2, :2].T + K[:2, 2]
    valid = ((z > .3) & (uv[:, 0] >= 0) & (uv[:, 0] < width)
             & (uv[:, 1] >= 0) & (uv[:, 1] < height))
    return uv, z, valid


def sample_rgb(clip, frame, points, views, K):
    """Depth-tested source color. A nearer foreground return must not color a wall."""
    cal = clip.calib[0]
    width, height = cal['w'], cal['h']
    colors = np.full((len(points), 3), .5, np.float32)
    seen = np.zeros(len(points), bool)
    for cam, view in enumerate(views):
        uv, z, valid = project(points, view, K, width, height)
        ids = np.flatnonzero(valid)
        pix = uv[ids, 1].astype(int) * width + uv[ids, 0].astype(int)
        depth = np.full(width * height, np.inf)
        np.minimum.at(depth, pix, z[ids])
        take = (~seen[ids]) & (z[ids] < depth[pix] + .12)
        ids, pix = ids[take], pix[take]
        image = np.asarray(Image.open(clip.image_path(frame, cam)).convert('RGB'))
        colors[ids] = image.reshape(-1, 3)[pix] / 255.
        seen[ids] = True
    return colors, seen


def reduce_points(xyz, rgb, seen, size, cap, protected_count=0):
    key = np.floor(xyz / size).astype(np.int32)
    # Prefer measured color without averaging across marking/vehicle boundaries.
    order = np.argsort(-seen.astype(int), kind='stable')
    _, take = np.unique(key[order], axis=0, return_index=True)
    take = order[take]
    if len(take) > cap:
        protected = take[take < protected_count]
        other = take[take >= protected_count]
        cap = max(cap, len(protected))
        take = np.concatenate([protected, other[np.random.default_rng(0).choice(len(other), min(len(other), cap-len(protected)), replace=False)]])
    xyz, rgb, seen = xyz[take], rgb[take], seen[take]
    if len(xyz) < 2:
        spacing = np.full(len(xyz), size, np.float32)
    else:
        d, _ = cKDTree(xyz).query(xyz, k=min(4, len(xyz)), workers=1)
        spacing = d[:, 1:].mean(1).clip(size * .5, .45).astype(np.float32)
    return xyz, rgb, seen, spacing


def ground_texture(clip, frame, points, owner, views, K, ground_at):
    """Lift source RGB onto LiDAR ground; no target images, hidden surfaces or box filling.

    Only pixels within 2.5 px of a first-return ground hit qualify. These are texture
    samples on a sensor-estimated surface, not new measured LiDAR returns.
    """
    width, height = clip.calib[0]['w'], clip.calib[0]['h']
    ground = (owner < 0) & (np.abs(points[:, 2] - ground_at(points[:, :2])) < .1)
    positions, colors = [], []
    vv, uu = np.mgrid[0:height:2, 0:width:2]
    pixels = np.stack([uu.ravel() + .5, vv.ravel() + .5, np.ones(uu.size)], -1)
    rays = pixels @ np.linalg.inv(K).T
    for cam, view in enumerate(views):
        uv, z, valid = project(points, view, K, width, height)
        ids = np.flatnonzero(valid); ids = ids[np.argsort(z[ids], kind='stable')]
        pixel = uv[ids, 1].astype(int) * width + uv[ids, 0].astype(int)
        _, first = np.unique(pixel, return_index=True); ids = ids[first]
        hit = np.zeros((height, width), bool)
        is_ground = np.zeros_like(hit)
        depth = np.zeros((height, width), np.float32)
        u, v = uv[ids].astype(int).T
        hit[v, u], is_ground[v, u], depth[v, u] = True, ground[ids], z[ids]
        distance, near = ndimage.distance_transform_edt(~hit, return_indices=True)
        c2w = np.linalg.inv(view)
        origin = c2w[:3, 3]
        direction = rays @ c2w[:3, :3].T
        good = (direction[:, 2] < -.04)
        t = (float(ground_at(origin[None, :2])[0]) - origin[2]) / np.minimum(direction[:, 2], -.001)
        for _ in range(2):
            xyz = origin + direction * t[:, None]
            t = (ground_at(xyz[:, :2]) - origin[2]) / np.minimum(direction[:, 2], -.001)
        xyz = origin + direction * t[:, None]
        ni = (near[0, vv, uu].ravel(), near[1, vv, uu].ravel())
        good &= ((distance[vv, uu].ravel() <= 2.5) & is_ground[ni] & (t > .3) & (t < 45.)
                 & (np.abs(t - depth[ni]) < .7))
        image = np.asarray(Image.open(clip.image_path(frame, cam)).convert('RGB'))
        positions.append(xyz[good]); colors.append(image[vv.ravel()[good], uu.ravel()[good]] / 255.)
    return np.concatenate(positions).astype(np.float32), np.concatenate(colors).astype(np.float32)


def actor_texture(clip, frame, points, owner, views, K):
    """Dense SOURCE RGB on locally supported actor surfaces; measured points stay intact.

    First-return ownership, <=2.25px support and a local plane constrain lifting.
    Color consistency applies only to NEW texels, never deletes measured thin parts.
    """
    width, height = clip.calib[0]['w'], clip.calib[0]['h']
    normals = np.zeros_like(points)
    planar = np.zeros(len(points), bool)
    for group in np.unique(owner[owner >= 0]):
        ids = np.flatnonzero(owner == group)
        if len(ids) < 8:continue
        _, near = cKDTree(points[ids]).query(points[ids], k=min(12,len(ids)), workers=1)
        local = points[ids[near]]
        centered = local - local.mean(1,keepdims=True)
        eigen, axes = np.linalg.eigh(np.einsum('nki,nkj->nij',centered,centered)/local.shape[1])
        normals[ids] = axes[:,:,0]
        planar[ids] = (eigen[:,0] < .15*eigen[:,1]) & (eigen[:,1] > 1e-5)
    yy, xx = np.mgrid[:height,:width]
    ray_c = np.stack([xx.ravel()+.5,yy.ravel()+.5,np.ones(xx.size)],-1) @ np.linalg.inv(K).T
    positions, colors, owners_out = [], [], []
    for cam, view in enumerate(views):
        uv, depth, valid = project(points,view,K,width,height)
        ids = np.flatnonzero(valid); ids=ids[np.argsort(depth[ids],kind='stable')]
        pixel=uv[ids,1].astype(int)*width+uv[ids,0].astype(int)
        _,first=np.unique(pixel,return_index=True); ids=ids[first]
        hit=np.full((height,width),-1,np.int64)
        u,v=uv[ids].astype(int).T;hit[v,u]=ids
        distance, nearest=ndimage.distance_transform_edt(hit<0,return_indices=True)
        adjacent=hit[tuple(nearest)].ravel()
        good=(distance.ravel()<=2.25)&(adjacent>=0)
        good &= owner[np.maximum(adjacent,0)]>=0
        selected=np.flatnonzero(good)
        if not len(selected):continue
        node=adjacent[selected]
        c2w=np.linalg.inv(view);origin=c2w[:3,3]
        ray=ray_c[selected]@c2w[:3,:3].T
        fallback=points[node]-origin
        fallback/=np.maximum(np.linalg.norm(fallback,axis=1,keepdims=True),1e-6)
        normal=np.where(planar[node,None],normals[node],fallback)
        denominator=(normal*ray).sum(-1)
        t=(normal*(points[node]-origin)).sum(-1)/np.where(np.abs(denominator)>.1,denominator,1.)
        p=origin+ray*t[:,None]
        image=np.asarray(Image.open(clip.image_path(frame,cam)).convert('RGB')).astype(np.float32)/255.
        color=image.reshape(-1,3)[selected]
        nu,nv=uv[node].astype(int).T
        color_edge=np.abs(color-image[nv,nu]).max(-1)
        permitted=((np.abs(denominator)>.1)&(t>.3)&(np.abs(t-depth[node])<.12)
                   &(np.linalg.norm(p-points[node],axis=1)<.22)&(color_edge<.18))
        positions.append(p[permitted]);colors.append(color[permitted]);owners_out.append(owner[node[permitted]])
    if not positions:return np.empty((0,3),np.float32),np.empty((0,3),np.float32),np.empty(0,np.int64)
    return np.concatenate(positions).astype(np.float32),np.concatenate(colors).astype(np.float32),np.concatenate(owners_out)


def make_episode(clip_dir, center, max_ground=64000, max_actor=4096, max_context=16000,
                 source_offsets=(-8, -4, 4, 8), articulated_single=False, include_stationary=False,
                 actor_textures=False, motion_consistency=False):
    clip = Clip(str(clip_dir))
    label_path = Path(clip_dir) / 'autolabel.json'
    al = json.loads(label_path.read_text(encoding='utf-8'))
    if al.get('label_revision') not in ('geometry-first-track-v7', 'geometry-first-track-v8-rgb-reviewed'):
        # Older data require explicit revalidation before this shared prior sees them.
        raise ValueError(f'{clip_dir}: expected v7 or RGB-reviewed v8 labels')
    poses = np.asarray(al['poses'])
    source_frames = [center + offset for offset in source_offsets]
    if center in source_frames or len(set(source_frames)) != len(source_frames):
        raise ValueError('Source frames must be unique and exclude the target')
    if min(source_frames) < 0 or max(source_frames) >= clip.n:
        raise ValueError('Episode exceeds clip')
    if motion_consistency:
        from motion import REVISION as MOTION_REVISION, code_hash, merge_ownership, register_sources, strict_tracks
        all_tracks = strict_tracks(al,clip.hz,include_stationary)
    else:
        all_tracks = reconstruction_tracks(al, include_stationary=include_stationary)
    cal = clip.calib[0]
    width, height = cal['w'], cal['h']
    if any((x['w'], x['h'], x['fovY']) != (width, height, cal['fovY']) for x in clip.calib):
        raise ValueError('Mixed camera intrinsics require a per-camera adapter')
    K = intrinsics(width, height, cal['fovY'])
    c2e = [np.vstack([x['c2e'], [0, 0, 0, 1]]) for x in clip.calib]
    def views(frame):
        return np.stack([np.linalg.inv(ego_to_w0(poses[frame]) @ x) for x in c2e]).astype(np.float32)
    clouds, colors, visible, owners = [], [], [], []
    visibility_clouds, visibility_owners = [], []
    visibility_rgb, visibility_seen = [], []
    anchor = poses[center, :2]
    for frame in source_frames:
        p = clip.points(frame)
        p = p[(p[:, 3] > 1.) & (p[:, 3] < 48.)]
        M = ego_to_w0(poses[frame])
        p = (p[:, :3] @ M[:3, :3].T + M[:3, 3]).astype(np.float32)
        p = p[np.linalg.norm(p[:, :2] - anchor, axis=1) < 42.]
        rgb, seen = sample_rgb(clip, frame, p, views(frame), K)
        all_owner = assign(p, all_tracks, frame)
        # Actors absent at the target are omitted from the reconstructed scene, but
        # they STILL occlude source RGB. Removing them before texture projection
        # would paint their source colors onto the road behind them.
        visibility_clouds.append(p)
        visibility_owners.append(all_owner)
        visibility_rgb.append(rgb); visibility_seen.append(seen)
    motion_events = {'merges': [], 'registration': []}
    if motion_consistency:
        all_tracks, motion_events['merges'] = merge_ownership(all_tracks,source_frames,
                                    visibility_clouds,visibility_owners,center)
        visibility_owners = [assign(p,all_tracks,f) for p,f in zip(visibility_clouds,source_frames)]
    tracks = [t for t in all_tracks if any(track_at(t,f) is not None for f in source_frames)
              and track_at(t,center) is not None]
    for frame,p,rgb,seen,all_owner in zip(source_frames,visibility_clouds,visibility_rgb,visibility_seen,visibility_owners):
        kept_ids = {t['id'] for t in tracks}
        keep = np.ones(len(p), bool)
        for ti, t in enumerate(all_tracks):
            if t['id'] not in kept_ids:
                keep[all_owner == ti] = False
        p, rgb, seen = p[keep], rgb[keep], seen[keep]
        clouds.append(p); colors.append(rgb); visible.append(seen)
        owners.append(assign(p, tracks, frame))
    source_actor, target_actor = {}, {}
    if motion_consistency:
        for ti,t in enumerate(tracks):
            source_actor[ti],target_actor[ti],event = register_sources(t,source_frames,clouds,colors,owners,ti,center)
            motion_events['registration'].append(event)
        # Identity evidence is not enough to fuse two fragments through an
        # unsupported motion model. Keep their original memberships in that case.
        rejected=set()
        for t,event in zip(tracks,motion_events['registration']):
            if not t.get('source_members') or event['accepted']:continue
            checks=event.get('source_holdouts',[])
            if not checks or np.mean([c['before'][0] for c in checks])>event.get('source_resolution',.07):
                rejected.add(t['id'])
        if rejected:
            motion_events['rolled_back_merges']=[e for e in motion_events['merges'] if e['primary'] in rejected]
            motion_events['merges']=[e for e in motion_events['merges'] if e['primary'] not in rejected]
            all_tracks=sorted([member for t in all_tracks for member in
                               (t['source_members'] if t['id'] in rejected else [t])],key=lambda t:t['id'])
            visibility_owners=[assign(p,all_tracks,f) for p,f in zip(visibility_clouds,source_frames)]
            tracks=[t for t in all_tracks if any(track_at(t,f) is not None for f in source_frames)
                    and track_at(t,center) is not None]
            clouds,colors,visible,owners=[],[],[],[]
            kept_ids={t['id'] for t in tracks}
            for f,p,c,v,o in zip(source_frames,visibility_clouds,visibility_rgb,visibility_seen,visibility_owners):
                keep=np.ones(len(p),bool)
                for i,t in enumerate(all_tracks):
                    if t['id'] not in kept_ids:keep[o==i]=False
                clouds.append(p[keep]);colors.append(c[keep]);visible.append(v[keep]);owners.append(assign(p[keep],tracks,f))
            source_actor,target_actor={},{}
            motion_events['registration']=[]
            for ti,t in enumerate(tracks):
                source_actor[ti],target_actor[ti],event=register_sources(t,source_frames,clouds,colors,owners,ti,center)
                motion_events['registration'].append(event)
    def actor_transform(ti,frame):
        return source_actor[ti][frame] if motion_consistency else ego_to_w0(track_at(tracks[ti],frame))
    # Ground classification is fitted ONLY from source geometry, never target returns.
    static = np.concatenate([p[o < 0] for p, o in zip(clouds, owners)])
    if len(static) < 100:
        raise ValueError('Too little source geometry')
    gmap, glo, gcell = ground_height_map(static)
    def ground_at(xy):
        ij = np.floor((xy - glo) / gcell).astype(int)
        ij = np.clip(ij, 0, np.array(gmap.shape) - 1)
        return gmap[ij[:, 0], ij[:, 1]]
    texture, texture_rgb = [], []
    actor_tex = []
    for frame, p, owner in zip(source_frames, visibility_clouds, visibility_owners):
        q, color = ground_texture(clip, frame, p, owner, views(frame), K, ground_at)
        texture.append(q); texture_rgb.append(color)
        if actor_textures:
            ap,ac,ao=actor_texture(clip,frame,p,owner,views(frame),K)
            # visibility owners index all_tracks, not the reduced target track list.
            actor_tex.append((ap,ac,ao))
    comp_pos, comp_dim, comp_kind, comp_track = [[0., 0., 0.]], [[40., 40., 10.]], [0], [-1]
    chunks = []
    # Each chunk stores local metric xyz, RGB, observed flag, spacing, component ID.
    def append(p, rgb, seen, kind, origin, dims, ti, size, cap, protected_count=0):
        if not len(p):
            return
        p, rgb, seen, spacing = reduce_points(p, rgb, seen, size, cap, protected_count=protected_count)
        if kind == 0:
            group = 0
        else:
            group = len(comp_kind)
            comp_pos.append(origin); comp_dim.append(dims); comp_kind.append(kind); comp_track.append(ti)
        chunks.append((p, rgb, seen, spacing, np.full(len(p), group, np.int64)))
    static_rgb = np.concatenate([c[o < 0] for c, o in zip(colors, owners)])
    static_seen = np.concatenate([c[o < 0] for c, o in zip(visible, owners)])
    gz = ground_at(static[:, :2])
    ground = (np.abs(static[:, 2] - gz) < .12)
    append(static[~ground], static_rgb[~ground], static_seen[~ground], 0, None, None, -1, .18, max_context)
    gp = np.concatenate([static[ground], *texture])
    gc = np.concatenate([static_rgb[ground], *texture_rgb])
    gs = np.concatenate([static_seen[ground], np.ones(sum(map(len, texture)), bool)])
    p, rgb, seen, _ = reduce_points(gp, gc, gs, .05, max_ground)
    tiles = np.floor(p[:, :2] / 6).astype(int)
    for tile in np.unique(tiles, axis=0):
        m = (tiles == tile).all(1)
        origin = np.array([*(tile * 6 + 3), 0.], np.float32)
        append(p[m] - origin, rgb[m], seen[m], 1, origin, [6., 6., 1.], -1, .05, max_ground)
    for ti, t in enumerate(tracks):
        pp, cc, vv = [], [], []
        observations = list(zip(source_frames, clouds, colors, visible, owners))
        if articulated_single and t['cls'] == 'pedestrian':
            # A pedestrian is NOT rigid over four frames: concatenating arm/leg poses
            # creates duplicate limbs. Select a supported nearest SOURCE observation.
            usable = [o for o in observations if int((o[4] == ti).sum()) >= 16]
            observations = sorted(usable, key=lambda o:(abs(o[0] - center), o[0]))[:1]
        for frame, p, rgb, seen, owner in observations:
            m = owner == ti
            pose = track_at(t, frame)
            if not m.any() or pose is None:
                continue
            if motion_consistency:
                T=actor_transform(ti,frame);q=(p[m]-T[:3,3])@T[:3,:3]
            else:
                q=p[m].copy();q[:,:2]-=pose[:2]
                c,s=np.cos(pose[2]),np.sin(pose[2]);q[:,:2]=q[:,:2]@np.array([[c,-s],[s,c]])
            pp.append(q); cc.append(rgb[m]); vv.append(seen[m])
        if pp and sum(map(len, pp)) >= 16:
            local = np.concatenate(pp)
            # Dimensions condition the prior, but use SOURCE support rather than target box extents.
            dims = np.maximum(np.ptp(local, axis=0), [.3, .3, .3]).tolist()
            color=np.concatenate(cc); observed=np.concatenate(vv); protected=len(local)
            if actor_textures:
                all_ti=next(i for i,other in enumerate(all_tracks) if other['id']==t['id'])
                extra, extra_rgb=[],[]
                for frame,(p,c_rgb,p_owner) in zip(source_frames,actor_tex):
                    if articulated_single and t['cls']=='pedestrian' and frame not in {o[0] for o in observations}:
                        continue
                    pose=track_at(t,frame);mask=p_owner==all_ti
                    if pose is None or not mask.any():continue
                    if motion_consistency:
                        T=actor_transform(ti,frame);q=(p[mask]-T[:3,3])@T[:3,:3]
                    else:
                        q=p[mask].copy();q[:,:2]-=pose[:2]
                        c,s=np.cos(pose[2]),np.sin(pose[2]);q[:,:2]=q[:,:2]@np.array([[c,-s],[s,c]])
                    extra.append(q);extra_rgb.append(c_rgb[mask])
                if extra:
                    local=np.concatenate([local,*extra]);color=np.concatenate([color,*extra_rgb])
                    observed=np.concatenate([observed,np.ones(sum(map(len,extra)),bool)])
            append(local, color, observed, CLASSES[t['cls']],
                   [0., 0., 0.], dims, ti, .025 if actor_textures else .05,
                   max(max_actor,12288) if actor_textures else max_actor, protected_count=protected if actor_textures else 0)
    xyz, rgb, seen, spacing, group = (np.concatenate([x[k] for x in chunks]) for k in range(5))
    neighbors = np.zeros((len(xyz), 8), np.int64)
    for gi in np.unique(group):
        ids = np.flatnonzero(group == gi)
        _, near = cKDTree(xyz[ids]).query(xyz[ids], k=min(8, len(ids)), workers=1)
        near = np.asarray(near).reshape(len(ids), -1)
        near = np.pad(near, ((0, 0), (0, 8 - near.shape[1])), mode='edge')
        neighbors[ids] = ids[near]
    # Per-target transform keeps the model independent of world location and object ID.
    transforms = np.tile(np.eye(4, dtype=np.float32), (len(comp_kind), 1, 1))
    transforms[:, :3, 3] = np.asarray(comp_pos)
    for j, ti in enumerate(comp_track):
        if ti >= 0:
            transforms[j] = target_actor[ti] if motion_consistency else ego_to_w0(track_at(tracks[ti], center))
    target = clip.points(center)
    target = target[(target[:, 3] > 1.) & (target[:, 3] < 48.)]
    M = ego_to_w0(poses[center])
    target = target[:, :3] @ M[:3, :3].T + M[:3, 3]
    target_owner = assign(target, tracks, center)
    target_kind = np.zeros(len(target), np.int64)
    ground_target = (np.abs(target[:, 2] - ground_at(target[:, :2])) < .12) & (target_owner < 0)
    target_kind[ground_target] = 1
    eligible = {ti for ti in comp_track if ti >= 0}
    for ti in eligible:
        target_kind[target_owner == ti] = CLASSES[tracks[ti]['cls']]
    targets = []
    for cam, view in enumerate(views(center)):
        uv, z, valid = project(target, view, K, width, height)
        ids = np.flatnonzero(valid)
        ids = ids[np.argsort(z[ids], kind='stable')]
        pixel = uv[ids, 1].astype(int) * width + uv[ids, 0].astype(int)
        _, first = np.unique(pixel, return_index=True)
        ids = ids[first]
        u, v = uv[ids].astype(int).T
        depth = np.full((height, width), np.inf, np.float32)
        kinds = np.zeros((height, width), np.int64)
        depth[v, u], kinds[v, u] = z[ids], target_kind[ids]
        # One-pixel support expansion; unknown pixels remain unsupervised, not background labels.
        valid = np.isfinite(depth)
        _, near = ndimage.distance_transform_edt(~valid, return_indices=True)
        distance = ndimage.distance_transform_edt(~valid)
        expanded = kinds[tuple(near)]
        expanded[distance > 1.5] = 0
        image = np.asarray(Image.open(clip.image_path(center, cam)).convert('RGB')).copy()
        targets.append({'rgb': torch.from_numpy(image), 'view': torch.from_numpy(view),
                        'depth': torch.from_numpy(depth), 'kind': torch.from_numpy(expanded)})
    result = {'revision': REVISION, 'clip': str(Path(clip_dir).resolve()), 'frame': center,
            'source_frames': source_frames, 'label_hash': fingerprint(label_path),
            'articulated_single': articulated_single,
            'include_stationary': include_stationary,
            'actor_textures': actor_textures,
            'actor_texture_samples': sum(len(x[0]) for x in actor_tex),
            'index_hash': fingerprint(Path(clip_dir) / 'index.json'),
            'sensor_signature': sensor_signature(clip),
            'xyz': torch.from_numpy(xyz).float(), 'rgb': torch.from_numpy(rgb).float(),
            'seen': torch.from_numpy(seen).float(), 'spacing': torch.from_numpy(spacing).float(),
            'group': torch.from_numpy(group), 'kind': torch.tensor(comp_kind),
            'neighbors': torch.from_numpy(neighbors),
            'texture_samples': sum(map(len, texture)),
            'sky_rgb': torch.from_numpy(source_sky(clip, source_frames)[0]),
            'sky_method': 'source-upper-flat-mode',
            'dims': torch.tensor(np.asarray(comp_dim), dtype=torch.float32),
            'transform': torch.from_numpy(transforms), 'K': torch.from_numpy(K),
            'track_ids': [tracks[ti]['id'] if ti >= 0 else None for ti in comp_track],
            'targets': targets, 'width': width, 'height': height}
    if motion_consistency:
        source_T=np.tile(np.eye(4,dtype=np.float32),(len(comp_kind),len(source_frames),1,1))
        alive=np.zeros((len(comp_kind),len(source_frames)),bool)
        for j,ti in enumerate(comp_track):
            if ti<0:continue
            for k,frame in enumerate(source_frames):
                if frame in source_actor[ti]:source_T[j,k]=source_actor[ti][frame];alive[j,k]=True
        result.update(motion_consistency=True,motion_revision=MOTION_REVISION,motion_code_hash=code_hash(),
                      motion_diagnostics=motion_events,actor_source_transform=torch.from_numpy(source_T),
                      actor_source_alive=torch.from_numpy(alive),
                      track_aliases=[tracks[ti].get('aliases',tracks[ti].get('linked',[tracks[ti]['id']])) if ti>=0 else [] for ti in comp_track])
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--episodes', type=int, default=3)
    ap.add_argument('--clips', nargs='*')
    ap.add_argument('--extra-root', action='append', default=[])
    ap.add_argument('--track-windows', action='store_true', help='补齐未覆盖轨迹及短摩托/行人窗口，仅由传感器标签选择')
    ap.add_argument('--reuse-cache', help='复用同版本已有普通窗口，不复制传感器缓存')
    ap.add_argument('--compress', action='store_true', help='新窗口使用无损压缩缓存')
    ap.add_argument('--shard', default='0/1', help='按片段分片，多个进程分别写清单，不共享临时文件')
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {'revision': REVISION, 'root': str(root.resolve()), 'episodes': []}
    clips = [p for r in [root, *map(Path, args.extra_root)] for p in sorted(r.iterdir()) if p.name.startswith(('tr-', 'te-'))
             and (p / 'index.json').exists() and (not args.clips or p.name in args.clips)]
    if len({p.name for p in clips}) != len(clips):
        raise ValueError('Clip names must be unique across roots')
    shard, shards = map(int, args.shard.split('/'))
    if not 0 <= shard < shards:
        raise ValueError('Invalid shard')
    clips = clips[shard::shards]
    manifest_name = f'manifest-{shard}.json' if shards > 1 else 'manifest.json'
    for path in clips:
        clip = Clip(str(path))
        centers = np.linspace(clip.n * .25, clip.n * .75, args.episodes).astype(int)
        windows = {(int(c), False) for c in centers}
        if args.track_windows:
            al = json.loads((path / 'autolabel.json').read_text(encoding='utf-8'))
            for track in moving_tracks(al, promote_short=True, class_aware=True):
                weak = set(track.get('weak_geometry_frames', []))
                observed = [f for f in track.get('observed_frames', track['frames'])
                            if 2 <= f < clip.n - 2 and f not in weak]
                if len(observed) < 3:
                    continue
                fractions = (.25, .5, .75) if track['cls'] in ('motorcycle', 'pedestrian') else (.5,)
                for fraction in fractions:
                    frame = observed[min(int(len(observed) * fraction), len(observed) - 1)]
                    # A source observation of THIS actor is required, not only a target label.
                    if any(frame + d in track['frames'] for d in (-2, -1, 1, 2)):
                        windows.add((frame, True))
        for center, near in sorted(windows):
            destination = out / f'{path.name}-{center:04d}{"-near" if near else ""}.pt'
            if args.compress:
                destination = destination.with_suffix('.pt.gz')
            if args.reuse_cache and not near:
                reused = Path(args.reuse_cache) / f'{path.name}-{center:04d}.pt'
                if reused.exists():
                    destination = reused
            expected = {'label_hash': fingerprint(path / 'autolabel.json'),
                        'index_hash': fingerprint(path / 'index.json'), 'sensor_signature': sensor_signature(clip)}
            if destination.exists():
                episode = load_episode(destination)
                if episode['revision'] != REVISION or any(episode[k] != v for k, v in expected.items()):
                    raise ValueError(f'Stale episode: {destination}; use a new cache directory')
            else:
                episode = make_episode(path, int(center), source_offsets=(-2, -1, 1, 2) if near else (-8, -4, 4, 8))
                atomic_save(episode, destination)
            manifest['episodes'].append({'path': str(destination.resolve()), 'clip': path.name,
                                         'frame': int(center), 'points': len(episode['xyz']),
                                         'kinds': [k for k in (1, 2, 3, 4)
                                                   if any(int((t['kind'] == k).sum()) >= 8 for t in episode['targets'])],
                                         'near': near})
            print(f'{path.name} f{center}: {len(episode["xyz"])} points, {len(episode["kind"])} components', flush=True)
        tmp = out / (manifest_name + '.tmp')
        tmp.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        os.replace(tmp, out / manifest_name)


if __name__ == '__main__':
    main()
