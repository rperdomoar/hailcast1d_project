"""Prueba de un embrión sobre campos precomputados de Masuelli y Oleiarz."""
import argparse
import json

from hailcast2d.cloudmodel import CloudModelXZ
from hailcast2d.trajectory import simulate_trajectory_2d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--first", type=int, default=10)
    parser.add_argument("--last", type=int, default=20)
    parser.add_argument("--interval-s", type=float, default=60.)
    parser.add_argument("--j", type=int, default=26)
    parser.add_argument("--x", type=float, default=1000.)
    parser.add_argument("--z", type=float, default=6000.)
    parser.add_argument("--diameter-mm", type=float, default=7.5)
    args = parser.parse_args()
    cloud = CloudModelXZ.read(args.directory, first=args.first, last=args.last,
                              interval_s=args.interval_s, j=args.j)
    temp = cloud.sample_xz(args.x, args.z, 0)[2]
    result = simulate_trajectory_2d(
        cloud, None, args.diameter_mm, args.z, temp, x0=args.x,
        dt=0.5, t_max=cloud.times[-1])
    print(json.dumps(dict(impact=result["impact"],
                          peak_lwc_kgm3=float(max(result["lwc_kgm3"]))), indent=2))


if __name__ == "__main__":
    main()
