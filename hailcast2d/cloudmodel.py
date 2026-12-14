"""Corte X-Z de CloudModel (Masuelli, reingeniería de Oleiarz).

Formato de la corrida estándar 50x50x45, paso 300 m y salidas sincronizadas
con estadísticas. Las posiciones se refieren a la malla original, en metros.
"""
from pathlib import Path

import numpy as np
from scipy.io import FortranFile
from scipy.interpolate import RegularGridInterpolator


class CloudModelXZ:
    """Campos absolutos en SI. No extrapola fuera del dominio común."""

    def __init__(self, times, x, z, fields):
        axes = tuple(np.asarray(v, dtype=float) for v in (times, x, z))
        for axis in axes:
            if (axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all()
                    or not (np.diff(axis) > 0).all()):
                raise ValueError("Se requieren ejes crecientes y finitos")
        if times[0] != 0 or z[0] != 0:
            raise ValueError("Usar tiempo relativo y altura AGL desde cero")
        fields = np.asarray(fields, dtype=float)
        if fields.shape != tuple(map(len, axes)) + (5,) or not np.isfinite(fields).all():
            raise ValueError("Se esperan cinco campos finitos en (t,x,z)")
        if np.any(fields[..., 2:4] <= 0) or np.any(fields[..., 4] < 0):
            raise ValueError("Temperatura, densidad o LWC inválidas")
        self.times, self.x, self.z = axes
        self.z_min, self.z_max = 0., float(z[-1])
        self._interp = RegularGridInterpolator(axes, fields, bounds_error=True)

    def sample_xz(self, x, z, t):
        """u, w (m/s), T (K), densidad y gotas de nube (kg/m³)."""
        if abs(t - self.times[-1]) < 1e-8:
            t = self.times[-1]
        return self._interp((t, x, z)).reshape(5)

    @classmethod
    def read(cls, directory, *, first, last, interval_s, j=26):
        """Índices inclusivos desde 1. j es el índice Fortran en la malla inicial."""
        root = Path(directory)
        if not 1 <= first < last or not 1 <= j <= 50 or interval_s <= 0:
            raise ValueError("Intervalo o corte inválido")
        base = np.loadtxt(root / "inis.da").reshape(9, 52)[:, 3:49]
        _, _, theta, exner, vapor, _, _, u, _ = base
        pos = np.loadtxt(root / "posnub.sa", ndmin=2)[first-1:last, :3]
        indices = np.arange(first, last+1)
        if not np.array_equal(pos[:, 0], indices):
            raise ValueError("Estadísticas ausentes o no sincronizadas")
        sx, sy = pos[:, 1:].astype(int).T
        left, right = 1 + max(sx), 50 + min(sx)
        if right <= left or np.any((j-sy < 1) | (j-sy > 50)):
            raise ValueError("Corte fuera del dominio común")
        frames = []
        for number, dx, dy in zip(indices, sx, sy):
            with FortranFile(root / f"nube{number:02d}.sal", "r") as f:
                raw = f.read_reals(np.float32).reshape((57, 57, 50, 12), order="F")
            # graba320: límites inferiores (-3,-3,-2). Deshacer traslación.
            a = raw[left-dx+3:right-dx+4, j-dy+3, 2:48].astype(float)
            pi = exner + a[..., 4]
            temp = (theta + a[..., 3]) * pi
            pressure = 101300. * pi**(1 / 0.2857)
            rho = pressure / (287.04 * temp) - (461.05/287.04 - 1) * (vapor + a[..., 5])
            frames.append(np.stack((u + a[..., 0], a[..., 2], temp, rho,
                                    np.maximum(a[..., 6], 0.)), axis=-1))
        return cls((indices-first)*interval_s, (np.arange(left, right+1)-25.5)*300.,
                   np.arange(46)*300., frames)
