import sys
import torch
import torch.nn as nn

# -------------------------------------------------------
# Make Pyraformer visible to Python
# Root folder MUST be the one that contains the package "pyraformer/"
# -------------------------------------------------------
PYRA_ROOT = "/path/to/CAML/Pyraformer"
if PYRA_ROOT not in sys.path:
    sys.path.insert(0, PYRA_ROOT)

# IMPORTANT: use the repo's actual module path (this one exists in your tree)
from pyraformer.Pyraformer_LR import Model as PyraformerBackbone


class PyraformerClassifier(nn.Module):
    """
    Use Pyraformer as an encoder feature extractor and add a binary head.
    """

    def __init__(
        self,
        input_dim,
        seq_len=32,
        d_model=128,
        n_heads=4,
        e_layers=2,
        d_ff=256,
        dropout=0.1,
    ):
        super().__init__()

        # -------------------------------------------------------
        # Args object: MUST include everything Pyraformer Model reads
        # -------------------------------------------------------
        class Args:
            def __init__(self):
                # ===== required by Model.__init__ =====
                self.seq_len = seq_len
                self.label_len = 16
                self.pred_len = 1
                self.predict_step = 1  # <-- THIS is what your error complains about

                self.enc_in = input_dim
                self.dec_in = input_dim
                self.c_out = 1
                self.input_size = input_dim

                self.d_model = d_model
                self.n_heads = n_heads
                self.e_layers = e_layers
                self.d_ff = d_ff
                self.factor = 3

                self.dropout = dropout
                self.activation = "gelu"
                self.output_attention = False

                # Pyraformer specifics used by the repo
                self.window_size = [2, 2, 2]
                self.inner_size = 3

                # the repo also expects decoder-related flags
                self.decoder = "FC"

                # embedding choices (keep these; they won’t hurt)
                self.embed = "timeF"
                self.freq = "h"

                # device flags
                self.use_gpu = True
                self.device = "cuda"

        args = Args()

        # -------------------------------------------------------
        # Backbone + head
        # -------------------------------------------------------
        self.backbone = PyraformerBackbone(args)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(d_model, 1)

    def forward(self, x, key_padding_mask=None):
        """
        x: (B, T, D)
        """
        B, T, D = x.shape

        # dummy time features expected by embedding
        x_mark = torch.zeros(B, T, 4, device=x.device)

        # Use backbone's encoder path (most repos have these attributes)
        # If your version doesn't expose enc_embedding/encoder, we’ll switch to calling forward().
        if hasattr(self.backbone, "enc_embedding") and hasattr(self.backbone, "encoder"):
            enc = self.backbone.enc_embedding(x, x_mark)
            enc, _ = self.backbone.encoder(enc, attn_mask=None)
        else:
            # fallback: call model forward with dummy decoder inputs
            dec_inp = torch.zeros(B, 1, D, device=x.device)
            dec_mark = torch.zeros(B, 1, 4, device=x.device)
            out = self.backbone(x, x_mark, dec_inp, dec_mark)
            enc = out  # treat as features

        # pool over time
        if enc.dim() == 3:  # (B,T,C)
            enc = enc.transpose(1, 2)  # (B,C,T)
        pooled = self.pool(enc).squeeze(-1)

        logit = self.classifier(pooled).squeeze(1)
        return logit
