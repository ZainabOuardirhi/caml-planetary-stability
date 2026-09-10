# Temporal model benchmark

The reported benchmark compared:

```text
TCN
GRU
InceptionTime
Informer
Pyraformer
FEDformer
Autoformer
Transformer
Transformer + Attention
```

All models were evaluated under the same data split, temporal window and optimization protocol.

The table currently tracked in `results/tables/benchmark_architectures.csv` corresponds to the benchmark reported in the CAML progress report.

External forecasting repositories are dependencies, not CAML source code. Only the classification adapters written during this project are retained in `src/caml/models/external/`.

The original benchmark notebooks on the CAML server can be imported with:

```bash
bash scripts/import_server_history.sh
```
