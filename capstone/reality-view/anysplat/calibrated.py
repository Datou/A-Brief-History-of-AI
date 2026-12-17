"""Use measured camera geometry consistently in BOTH unprojection and rendering."""
from contextlib import contextmanager
import torch
from src.model.encoder import anysplat as encoder_module


def geometry(sample, meters_per_unit=1.):
    c2w = torch.linalg.inv(sample['c2e'][:, :1]) @ sample['c2e']
    c2w = c2w.clone()
    c2w[..., :3, 3] /= meters_per_unit
    w2c = torch.linalg.inv(c2w)[..., :3, :]
    return c2w, w2c, sample['K']


@contextmanager
def fixed_geometry(sample, meters_per_unit=1.):
    """Process-local official encoder dependency injection, restored on exceptions.

    Merely swapping the decoder cameras leaves Gaussians in the wrong rays/world.
    Replace the camera conversion before depth unprojection, voxel fusion and SH
    rendering. No weights change, no target image/mesh/identity is consulted.
    """
    c2w, w2c, K = geometry(sample, meters_per_unit)
    original = encoder_module.pose_encoding_to_extri_intri

    def measured_geometry(pose_encoding, image_size_hw=None, **kwargs):
        assert pose_encoding.shape[:2] == w2c.shape[:2]
        assert tuple(image_size_hw) == tuple(sample['image'].shape[-2:])
        # The pose head can emit BF16; measured rotations/intrinsics must retain
        # sensor precision rather than inheriting that activation dtype.
        return w2c.to(device=pose_encoding.device,dtype=torch.float32), K.to(device=pose_encoding.device,dtype=torch.float32)

    try:
        encoder_module.pose_encoding_to_extri_intri = measured_geometry
        yield
    finally:
        encoder_module.pose_encoding_to_extri_intri = original
