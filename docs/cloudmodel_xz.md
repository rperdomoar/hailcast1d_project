# HAILCAST 2D con crecimiento seco y CloudModel

Modelo de nube de Masuelli (2000), reingeniería de Oleiarz
([FaMAF](https://www.famaf.unc.edu.ar/la-facultad/institucional/secretar%C3%ADas/secretaria-academica/reingenieria-de-un-modelo-de-simulacion-de-nubes-con-arquitectura-modular-defensa-de-trabajo-especial-de-la-licenciatura-en-ciencias-de-la-computacion/)).
El submódulo [CloudModel](https://github.com/Diegoolei/cloudmodel/tree/230d47c525e9db0ec5947bf4bb573f09ee56d3ee)
fija la fuente consultada. Para inspeccionarla ejecutar
`git submodule update --init external/cloudmodel`. La corrida de prueba utiliza
la distribución binaria 1.0.1, sin exigir compilación de esa revisión.

## Reproducir la prueba idealizada

Desde la raíz, con Python 3.12 en Linux y un directorio de salida nuevo.
CloudModel crea archivos de varios cientos de MB. El lector por sí solo
requiere NumPy y SciPy. El modelo atmosférico se ejecuta por separado.

```bash
python -m pip install numpy scipy matplotlib metpy pytest cloudmodel==1.0.1
python -m pytest -q
python - <<'PY'
from cloudmodel.cloud_read import CloudSimulation
CloudSimulation(20, 1, 1, 20, directory='outputs/cm_demo/').run_model()
PY
python run_cloudmodel_xz.py outputs/cm_demo
```

La salida de los minutos 10 a 20 alimenta una trayectoria desde 6000 m AGL,
x=1000 m, j=26, D=7,5 mm. Tiempo relativo al minuto 10. En la prueba local
hubo impacto a 546,60 s con D=6,899 mm y E=0,00542 J. Pico de agua de nube
en la trayectoria de 0,124 g/m³. Este ensayo verifica el flujo de datos.
Falta simular con perfiles IGRA, comprobar el régimen de crecimiento y
validar contra observaciones de campo.

## Convenciones y alcance

- Acoplamiento unidireccional en un plano fijo X-Z. Se ignora la deriva en Y.
  El integrador consulta u, w, T, densidad y agua de nube en cada etapa RK4.
  Sin gaussiana adicional, sin realimentación y sin sumar lluvia ni granizo bulk.
- Salida estándar de una corrida nueva. Grilla 50 × 50 × 45, 300 m,
  archivos nubeNN.sal Fortran secuenciales float32, posnub.sa con estadísticas
  al mismo intervalo que los campos e inis.da de respaldo en texto.
  El intervalo real en segundos se declara con --interval-s. Sin reinicios.
  Se corrigen traslaciones enteras de la malla y se usa el dominio común.
  x=0 a mitad de los índices 25 y 26. Interpolación lineal en t, x y z.
  Se rechazan salidas fuera del corte. Revisar colocación de velocidades y
  bordes antes de usar para inferencias cuantitativas.
- Se reconstruye T con temperatura potencial y Exner totales, y densidad
  con vapor total según src/model_aux.f90. Se interpreta drop_base como
  kg/m³ y se recortan negativos a cero. La acreción requiere aire bajo 0 °C
  y piedra a 0 °C o menos. Fusión y erosión siguen siendo empíricas.
  No se ha implementado crecimiento húmedo ni un balance de película líquida.
- El modo 2D con radio finito y el corte nuevo usan arrastre vectorial,
  gravedad y empuje. Se quitó el término de velocidad sumado a aceleración
  y la sustentación empírica. Porosidad de aire con masa despreciable,
  densidad (1-phi) rho_ice, volumen esférico y masa inicial con rho_init.
  Se admite phi=0. Los argumentos históricos rho_water, C_d y tau_updraft
  no controlan este modo. Sin radio y con perfil vertical sigue el modo 1D histórico.

## Control con sondeo y nube parametrizada

```bash
python run_cordoba_20210127.py --n-members 5 --seed 42
```

Córdoba 27/01/2021, sondeo 12 UTC. Medias sobre cinco impactos por versión.

| Versión | D (mm) | Energía por piedra (J) |
|---|---:|---:|
| Base 24a1183 | 7,696 | 0,02356 |
| 2D corregida | 7,516 | 0,01105 |

Cambian simultáneamente masa inicial, dinámica y colección. No se puede
atribuir la diferencia a un solo parámetro. Falta aislar la sensibilidad
a densidad, erosión y residencia en agua sobreenfriada. El ensayo idealizado
anterior corresponde a otro ambiente y no integra esta comparación.
