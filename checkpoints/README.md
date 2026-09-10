# Checkpoint

The current downstream analyses use:

```text
Megno-Lyapunov_TransformerAttn_best.pt
```

Expected repository location:

```text
checkpoints/Megno-Lyapunov_TransformerAttn_best.pt
```

On the CAML server:

```bash
bash scripts/stage_checkpoint.sh
```

Then verify the file size:

```bash
ls -lh checkpoints/Megno-Lyapunov_TransformerAttn_best.pt
```

If the file is under GitHub's single-file limit it can be committed directly. If it exceeds 100 MB, use Git LFS or a GitHub release asset.

Expected architecture:

```text
input_dim = 23
model_dim = 128
n_heads = 4
n_layers = 4
ff_dim = 256
dropout = 0.1
```
