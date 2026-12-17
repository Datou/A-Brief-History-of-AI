"""Source-only local surface covariance. No image targets, model names or references."""
import numpy as np
import torch
from scipy.spatial.transform import Rotation


def surface_parameters(episode):
    xyz = episode['xyz'].numpy()
    near = xyz[episode['neighbors'].numpy()]
    centered = near - near.mean(1, keepdims=True)
    covariance = np.einsum('nki,nkj->nij', centered, centered) / near.shape[1]
    eigenvalues, axes = np.linalg.eigh(covariance)
    # Columns are principal directions; enforce proper rotation before converting.
    axes[np.linalg.det(axes) < 0, :, 0] *= -1
    q = Rotation.from_matrix(axes).as_quat()[:, [3, 0, 1, 2]].astype(np.float32)
    spacing = episode['spacing'].numpy()
    scales = np.repeat(spacing[:, None], 3, axis=1)
    kind = episode['kind'][episode['group']].numpy()
    # Do not flatten volumetric/unstable neighborhoods or merge unrelated components.
    planar = ((eigenvalues[:, 0] < .15 * eigenvalues[:, 1])
              & (eigenvalues[:, 1] > 1e-5) & ((kind == 2) | (kind == 3)))
    scales[planar, 0] = np.maximum(.006, spacing[planar] * .1)
    scales[planar, 1:] *= .65
    q[~planar] = [1., 0., 0., 0.]
    return torch.from_numpy(scales), torch.from_numpy(q), torch.from_numpy(planar)
