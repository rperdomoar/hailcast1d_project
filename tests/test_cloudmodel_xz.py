import numpy as np
import pytest
from scipy.io import FortranFile

from hailcast2d.cloudmodel import CloudModelXZ
from hailcast2d.trajectory import simulate_trajectory_2d


def profile(w=0., u=0., water=0., temp=260.):
    fields = np.broadcast_to([u, w, temp, 1., water], (2, 2, 2, 5))
    return CloudModelXZ([0, 60], [-1000, 1000], [0, 2000], fields)


def run(cloud, **kwargs):
    return simulate_trajectory_2d(cloud, None, 7.5, 1000., 260.,
                                  t_max=1., k_wind=0., **kwargs)


def test_mass_radius_porosity():
    r = run(profile(water=.001))
    assert r["radius"][0] == pytest.approx(.00375)
    assert r["density"][0] == pytest.approx(500.)
    np.testing.assert_allclose(r["density"], (1-r["porosity"])*900)
    np.testing.assert_allclose(r["mass"], 4*np.pi/3*r["density"]*r["radius"]**3)
    with pytest.raises(ValueError):
        run(profile(), rho_init=950.)


def test_relative_drag_only():
    a = run(profile())
    b = run(profile(w=10., u=3.), v0=10., vx0=3.)
    np.testing.assert_allclose(a["velocity"]+10., b["velocity"], atol=1.e-10)
    np.testing.assert_allclose(b["vx"], 3.)


def test_dry_only():
    cold = run(profile(u=8., water=.001))
    warm = run(profile(u=8., water=.001, temp=280.))
    assert cold["mass"][-1] > cold["mass"][0]
    assert warm["mass"][-1] == warm["mass"][0]
    assert cold["coupling"] == "cloudmodel_xz"


def test_reader_moving_grid(tmp_path):
    base = np.zeros((9, 52))
    base[2], base[3], base[7] = 260., 1., 4.
    np.savetxt(tmp_path/"inis.da", base)
    np.savetxt(tmp_path/"posnub.sa", [[1, 0, 0], [2, 1, -1]])
    for n in [1, 2]:
        a = np.zeros((57, 57, 50, 12), dtype="f")
        # i=26, j=26, k=10 on the original grid
        a[30-n, 28+n, 12, [0, 2, 3, 6]] = [2, n*2, 1, .001]
        with FortranFile(tmp_path/f"nube{n:02d}.sal", "w") as f:
            f.write_record(a.ravel(order="F"))
    cloud = CloudModelXZ.read(tmp_path, first=1, last=2, interval_s=60)
    u, w, temp, rho, lwc = cloud.sample_xz(150., 3000., 30.)
    np.testing.assert_allclose([u, w, temp, rho, lwc], [6, 3, 261, 101300/(287.04*261), .001])
    assert cloud.sample_xz(0., 2850., 30.)[1] == pytest.approx(.75)
    with pytest.raises(ValueError):
        cloud.sample_xz(0., 1000., 61.)
