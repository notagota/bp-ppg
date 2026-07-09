"""
Addestramento della Residual U-Net 1D con PELF (o MSE come baseline).

Richiede GPU (vincolo dichiarato nello spec: la U-Net a 125 Hz non e' pratica su CPU).
Esempio:
  python train.py --data-dir data --loss pelf --epochs 50
  python train.py --data-dir data --loss mse  --epochs 50   # baseline di confronto
"""

import argparse
import os

import numpy as np
from tensorflow.keras import callbacks, optimizers

import config
from losses import LOSSES, mae_abp, mse_abp
from model import build_unet


def load_split(data_dir, split):
    d = np.load(os.path.join(data_dir, f"{split}.npz"))
    return d["X"], d["Y"]


def main():
    ap = argparse.ArgumentParser(description="Training U-Net ABP")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--loss", choices=list(LOSSES), default="pelf")
    ap.add_argument("--activation", choices=["relu", "gelu", "silu"],
                    default=config.ACTIVATION,
                    help="attivazione dei blocchi residui (ablation relu/gelu/silu)")
    ap.add_argument("--dataset", choices=list(config.DATASETS), default=config.DATASET,
                    help="variante De Palma (solo per il nome del checkpoint): A1..A4")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=None,
                    help="batch size (default 64; 256 con --paper-mode)")
    ap.add_argument("--paper-mode", action="store_true",
                    help="riproduzione De Palma: batch size 256 (config.PAPER_BATCH)")
    ap.add_argument("--out-dir", default="checkpoints")
    args = ap.parse_args()

    batch = args.batch if args.batch is not None else (
        config.PAPER_BATCH if args.paper_mode else 64)

    X_tr, Y_tr = load_split(args.data_dir, "train")
    X_va, Y_va = load_split(args.data_dir, "val")
    seg_len, in_channels = X_tr.shape[1], X_tr.shape[2]  # dedotti dai dati (1024, 1 o 3)
    print(f"Train X={X_tr.shape}  Val X={X_va.shape}  dataset={args.dataset}  "
          f"loss={args.loss}  act={args.activation}  canali={in_channels}  "
          f"batch={batch}  paper_mode={args.paper_mode}")

    model = build_unet(seg_len=seg_len, activation=args.activation, in_channels=in_channels)
    model.compile(optimizer=optimizers.Adam(1e-3),
                  loss=LOSSES[args.loss],
                  metrics=[mae_abp, mse_abp])

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt = os.path.join(args.out_dir,
                        f"unet_{args.loss}_{args.activation}_{args.dataset}.keras")
    cbs = [
        callbacks.ModelCheckpoint(ckpt, monitor="val_loss", save_best_only=True, verbose=1),
        callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, verbose=1),
    ]

    model.fit(X_tr, Y_tr, validation_data=(X_va, Y_va),
              epochs=args.epochs, batch_size=batch, callbacks=cbs)
    print(f"Miglior modello salvato in {ckpt}")


if __name__ == "__main__":
    main()
