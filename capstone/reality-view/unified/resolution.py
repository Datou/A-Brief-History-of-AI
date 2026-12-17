"""Conservative source-camera footprint for actor splats, never a target-camera cap."""
import json
from pathlib import Path
import numpy as np
import torch
from data import Clip, ego_to_w0, reconstruction_tracks, track_at


def source_footprint(episode, pixels=.8, context_pixels=None):
    if context_pixels is not None and (not np.isfinite(context_pixels) or context_pixels <= 0):
        raise ValueError('Context source pixel size must be positive')
    clip=Clip(episode['clip'])
    labels=json.loads((Path(episode['clip'])/'autolabel.json').read_text(encoding='utf-8'))
    tracks={t['id']:t for t in reconstruction_tracks(labels,episode.get('include_stationary',False))}
    xyz=episode['xyz'].numpy();groups=episode['group'].numpy()
    cap=np.full(len(xyz),np.inf,np.float32)
    f=float(episode['K'][0,0])
    camera_centers=[np.asarray(c['c2e'])[:,3] for c in clip.calib]
    for group,kind in enumerate(episode['kind'].tolist()):
        if kind<2:continue
        nodes=np.flatnonzero(groups==group)
        track=tracks.get(episode['track_ids'][group])
        if track is None and 'actor_source_transform' not in episode:
            raise ValueError('Actor track missing from source label policy')
        distance=np.full(len(nodes),np.inf)
        for k,frame in enumerate(episode['source_frames']):
            if 'actor_source_transform' in episode:
                if not episode['actor_source_alive'][group,k]:continue
                T=episode['actor_source_transform'][group,k].numpy()
            else:
                actor=track_at(track,frame)
                if actor is None:continue
                T=ego_to_w0(actor)
            points=xyz[nodes]@T[:3,:3].T+T[:3,3]
            ego=ego_to_w0(labels['poses'][frame])
            for center in camera_centers:
                origin=ego[:3,:3]@center+ego[:3,3]
                distance=np.minimum(distance,np.linalg.norm(points-origin,axis=1))
        # radial range / f slightly overestimates a source pixel off-axis, so this
        # does not claim a subpixel reconstruction from sparse/occluded measurements.
        cap[nodes]=np.maximum(.002,pixels*distance/f)
    if context_pixels is not None:
        # Fixed background also occludes actors. Oversized background spheres must
        # not cover a person simply because the actor head cannot edit the context.
        nodes=np.flatnonzero(episode['kind'].numpy()[groups]==0)
        distance=np.full(len(nodes),np.inf)
        for frame in episode['source_frames']:
            ego=ego_to_w0(labels['poses'][frame])
            for center in camera_centers:
                origin=ego[:3,:3]@center+ego[:3,3]
                distance=np.minimum(distance,np.linalg.norm(xyz[nodes]-origin,axis=1))
        cap[nodes]=np.maximum(.002,context_pixels*distance/f)
    return torch.from_numpy(cap)
