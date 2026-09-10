# Data layout

The full CAML dataset is not committed.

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

`label.csv` must contain:

```text
runstring
charline_stability
```

Current convention:

```text
0 = unstable
1 = stable
```

## Masses

The mass file must contain:

```text
runstring
m1
m2
m3
```

## Temporal columns

The selected C + MEGNO + Lyapunov checkpoint uses:

```text
a1 e1 i1 Omega1 omega1 M1
a2 e2 i2 Omega2 omega2 M2
a3 e3 i3 Omega3 omega3 M3
megno lyapunov
```

`temps` is used when available as the physical time coordinate.

The current model uses a 128-timestep window. One timestep corresponds to 100 physical years.
