"""Same confidence-weighted voxel fusion, with stable-order segmented reductions."""
from types import MethodType
import torch


def voxel_fusion(img_feat, pts3d, voxel_size, conf):
    points = pts3d.permute(0,2,3,1).flatten(0,2)
    features = img_feat.permute(0,2,3,1).flatten(0,2)
    _, inverse, counts = torch.unique((points/voxel_size).round().int(),dim=0,return_inverse=True,return_counts=True)
    order = torch.argsort(inverse,stable=True)
    group = inverse[order]
    scores = conf.flatten()[order]
    maxima = torch.segment_reduce(scores,reduce='max',lengths=counts)
    exp = torch.exp(scores-maxima[group])
    denom = torch.segment_reduce(exp,reduce='sum',lengths=counts)
    weights = (exp/(denom[group]+1e-6))[:,None]
    positions = torch.segment_reduce(points[order]*weights,reduce='sum',lengths=counts)
    values = torch.segment_reduce(features[order]*weights,reduce='sum',lengths=counts)
    return positions,values


def enable(model):
    if getattr(model.encoder,'stable_fusion_enabled',False):return
    def fused(self,img_feat,pts3d,voxel_size,conf=None):
        if conf is None:raise ValueError('Official confidence-weighted fusion needs confidence')
        return voxel_fusion(img_feat,pts3d,voxel_size,conf)
    model.encoder.voxelizaton_with_fusion=MethodType(fused,model.encoder)
    model.encoder.stable_fusion_enabled=True
