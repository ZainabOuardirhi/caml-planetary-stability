# Data

The dataset is not committed to the repository.

Expected inputs:

```text
Dataset/
├── EvolutionParquet/
│   └── label.csv
└── dataset_ALL_CHAOS/
    ├── param0000001.parquet
    ├── param0000002.parquet
    └── ...
CI1 1_fixed.csv
```

## Labels

Required columns:

- `runstring`
- `charline_stability`

Current convention:

- `0`: unstable
- `1`: stable

## Mass table

Required columns:

- `runstring`
- `m1`
- `m2`
- `m3`

## Parquet trajectories

The current C+MEGNO+Lyapunov checkpoint expects the following temporal columns:

```text
a1 e1 i1 Omega1 omega1 M1
a2 e2 i2 Omega2 omega2 M2
a3 e3 i3 Omega3 omega3 M3
megno lyapunov
```

If present, `temps` is used as the physical time coordinate.

The current analysis uses 100 years per model timestep.
