"""
Valutazione sul test set inter-subject.

Ricostruisce l'onda ABP, ne estrae SBP (media picchi) e DBP (media minimi) con la
stessa logica di peaks.py usata on-device, e calcola RMSE/MAE separati per SBP e DBP
(Tabella 1 di De Palma). Puo' confrontare piu' modelli (MSE vs PELF, 8 s vs 30 s).

Esempio:
  python evaluate.py --data-dir data --models checkpoints/unet_pelf_1024.keras \
                                              checkpoints/unet_mse_1024.keras
"""

import argparse
import os

import numpy as np
from tensorflow.keras import models as kmodels

import config
from peaks import sbp_dbp_from_abp


def load_test(data_dir):
    d = np.load(os.path.join(data_dir, "test.npz"))
    # min_dist dipende dalla fs effettiva (125 Hz per A1/A3, ~34 Hz per A2/A4).
    min_dist = int(d["min_dist"]) if "min_dist" in d.files else config.MIN_PEAK_DIST
    return d["X"], d["Y"], min_dist


def metrics(pred_abp, true_abp, min_dist=config.MIN_PEAK_DIST):
    """Metriche per SBP e DBP su tutti i segmenti del test.

    Oltre a RMSE/MAE, aggiunge le metriche cliniche standard (AAMI):
    - ME = bias = mean(pred - true); SD = std(pred - true).
    - AAMI pass = |ME| <= 5 mmHg e SD <= 8 mmHg (sia per SBP che per DBP).
    """
    sbp_p, dbp_p, sbp_t, dbp_t = [], [], [], []
    for i in range(len(pred_abp)):
        sp, dp = sbp_dbp_from_abp(pred_abp[i, :, 0], min_dist)
        st, dt = sbp_dbp_from_abp(true_abp[i, :, 0], min_dist)
        sbp_p.append(sp); dbp_p.append(dp); sbp_t.append(st); dbp_t.append(dt)
    sbp_p, dbp_p = np.array(sbp_p), np.array(dbp_p)
    sbp_t, dbp_t = np.array(sbp_t), np.array(dbp_t)

    def rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))
    def mae(a, b): return float(np.mean(np.abs(a - b)))
    def me(a, b): return float(np.mean(a - b))    # bias (errore medio con segno)
    def sd(a, b): return float(np.std(a - b))     # deviazione standard dell'errore
    aami = (abs(me(sbp_p, sbp_t)) <= 5 and sd(sbp_p, sbp_t) <= 8 and
            abs(me(dbp_p, dbp_t)) <= 5 and sd(dbp_p, dbp_t) <= 8)
    return {
        "SBP_RMSE": rmse(sbp_p, sbp_t), "SBP_MAE": mae(sbp_p, sbp_t),
        "SBP_ME": me(sbp_p, sbp_t), "SBP_SD": sd(sbp_p, sbp_t),
        "DBP_RMSE": rmse(dbp_p, dbp_t), "DBP_MAE": mae(dbp_p, dbp_t),
        "DBP_ME": me(dbp_p, dbp_t), "DBP_SD": sd(dbp_p, dbp_t),
        "AAMI": "PASS" if aami else "fail",
    }


def main():
    ap = argparse.ArgumentParser(description="Valutazione SBP/DBP: RMSE/MAE + ME/SD/AAMI")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--models", nargs="+", required=True)
    args = ap.parse_args()

    X_te, Y_te, min_dist = load_test(args.data_dir)
    print(f"Test X={X_te.shape}  (min_dist picchi={min_dist})\n")
    header = (f"{'modello':<28} {'SBP_RMSE':>8} {'SBP_MAE':>7} {'SBP_ME':>7} {'SBP_SD':>7}  "
              f"{'DBP_RMSE':>8} {'DBP_MAE':>7} {'DBP_ME':>7} {'DBP_SD':>7}  {'AAMI':>4}")
    print(header)
    print("-" * len(header))
    for path in args.models:
        # compile=False: non serve la custom loss per la sola inferenza
        model = kmodels.load_model(path, compile=False)
        pred = model.predict(X_te, verbose=0)
        m = metrics(pred, Y_te, min_dist)
        print(f"{os.path.basename(path):<28} {m['SBP_RMSE']:8.2f} {m['SBP_MAE']:7.2f} "
              f"{m['SBP_ME']:+7.2f} {m['SBP_SD']:7.2f}  {m['DBP_RMSE']:8.2f} {m['DBP_MAE']:7.2f} "
              f"{m['DBP_ME']:+7.2f} {m['DBP_SD']:7.2f}  {m['AAMI']:>4}")


if __name__ == "__main__":
    main()
