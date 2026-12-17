"""Evaluation mask is native-sensor based, including first-return occlusion."""
import numpy as np

from audit_actors import sensor_projections
from data import ego_to_w0, project


def main():
    K = np.array([[40.,0.,40.],[0.,40.,30.],[0.,0.,1.]])
    calibration = [{'c2e':np.eye(4)[:3].tolist()}]
    points = np.array([[0.,0.,5.,5.],[0.,0.,10.,10.],[2.,1.,5.,np.sqrt(30.)],
                       [-2.,0.,60.,60.],[0.,0.,.1,.1]],np.float32)
    uv,z,valid,depth = sensor_projections(points,calibration,K,80,60)[0]
    assert valid[:4].all() and not valid[4]
    assert depth[30,40]==5. and depth[38,56]==5.
    assert not (z[1] <= depth[int(uv[1,1]),int(uv[1,0])]+.15)
    assert np.isinf(depth[int(uv[3,1]),int(uv[3,0])])
    for pose in ([0.,0.,0.],[20.,-13.,2.7],[-51.,120.,-2.9]):
        E=ego_to_w0(pose);world=points[:,:3]@E[:3,:3].T+E[:3,3]
        uv_world,z_world,valid_world=project(world,np.linalg.inv(E),K,80,60)
        np.testing.assert_allclose(uv_world[valid],uv[valid],atol=1e-3)
        np.testing.assert_allclose(z_world[valid],z[valid],atol=1e-4)
        assert np.array_equal(valid_world,valid)
    empty = np.zeros((0,4),np.float32)
    assert np.isinf(sensor_projections(empty,calibration,K,80,60)[0][3]).all()
    print('PASS native evaluation projection, first-return occlusion, range filtering, pose invariance, empty cloud')


if __name__ == '__main__':
    main()
