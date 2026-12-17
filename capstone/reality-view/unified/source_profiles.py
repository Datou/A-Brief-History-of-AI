"""Combine source-only component representations without changing sensors or identities."""
import copy
import numpy as np
import torch
from scipy.spatial import cKDTree


def freeze_targets(candidate, reference):
    """A source-only A/B must not silently change which target pixels are scored."""
    for key in ('clip','frame','source_frames','label_hash','index_hash','sensor_signature'):
        if candidate[key] != reference[key]:
            raise ValueError(f'Source profiles differ in {key}')
    if len(candidate['targets']) != len(reference['targets']):
        raise ValueError('Target camera counts differ')
    for new,old in zip(candidate['targets'],reference['targets']):
        for key in ('rgb','depth','view'):
            if not torch.equal(new[key],old[key]):
                raise ValueError(f'Target sensors differ in {key}')
    # Only supervision is copied. Every source geometry/color/feature tensor remains
    # the candidate's; no target sensor is used to initialize the reconstruction.
    result=dict(candidate)
    result['targets']=[dict(t,kind=t['kind'].clone()) for t in reference['targets']]
    result['target_profile']='frozen-reference-supervision'
    return result


def retain_multiframe_people(candidate, reference):
    """Keep new static-actor ownership but reject a lossy single-source person ablation."""
    for key in ('clip', 'frame', 'source_frames', 'label_hash', 'index_hash', 'sensor_signature'):
        if candidate[key] != reference[key]:
            raise ValueError(f'Source profiles differ in {key}')
    result = copy.deepcopy(candidate)
    lookup = {track: i for i, track in enumerate(reference['track_ids']) if reference['kind'][i] == 4}
    groups = [(candidate, i) for i in range(len(candidate['kind']))]
    replaced = set()
    for i, track in enumerate(candidate['track_ids']):
        if candidate['kind'][i] == 4 and track in lookup:
            groups[i] = (reference, lookup[track]); replaced.add(track)
    for track, i in lookup.items():
        if track not in replaced and track not in candidate['track_ids']:
            groups.append((reference, i))
    pieces = {key: [] for key in ('xyz', 'rgb', 'seen', 'spacing', 'group')}
    dims, kinds, transforms, ids = [], [], [], []
    for j, (episode, i) in enumerate(groups):
        mask = episode['group'] == i
        for key in ('xyz', 'rgb', 'seen', 'spacing'):
            pieces[key].append(episode[key][mask])
        pieces['group'].append(torch.full((int(mask.sum()),), j, dtype=torch.long))
        dims.append(episode['dims'][i]); kinds.append(episode['kind'][i])
        transforms.append(episode['transform'][i]); ids.append(episode['track_ids'][i])
    result.update({key: torch.cat(value) for key, value in pieces.items()})
    result.update(dims=torch.stack(dims), kind=torch.stack(kinds), transform=torch.stack(transforms), track_ids=ids)
    xyz=result['xyz'].numpy(); neighbors=np.zeros((len(xyz),8),np.int64)
    for j in range(len(groups)):
        nodes=np.flatnonzero(result['group'].numpy()==j)
        if not len(nodes):continue
        _, near=cKDTree(xyz[nodes]).query(xyz[nodes],k=min(8,len(nodes)),workers=1)
        near=np.asarray(near).reshape(len(nodes),-1)
        near=np.pad(near,((0,0),(0,8-near.shape[1])),mode='edge')
        neighbors[nodes]=nodes[near]
    result['neighbors']=torch.from_numpy(neighbors)
    for dst, src in zip(result['targets'],reference['targets']):
        restore=(dst['kind']==0)&(src['kind']==4)
        dst['kind'][restore]=4
    result['articulated_single']=False
    result['source_profile']='stationary actors plus retained multiframe people'
    return result
