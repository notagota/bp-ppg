"""
PELF (Peak Enhancing Loss Function) e baseline MSE.

Il target y_true e' "impacchettato" come (seg_len, 2):
  canale 0 = ABP di riferimento (mmHg)
  canale 1 = pesi w (alti vicino a picchi sistolici / minimi diastolici)
y_pred ha shape (seg_len, 1).
"""

import tensorflow as tf


def _split(y_true):
    abp = y_true[..., 0:1]
    w = y_true[..., 1:2]
    return abp, w


def pelf(y_true, y_pred):
    """MSE pesata: peso maggiore vicino a sistole/diastole (PELF)."""
    abp, w = _split(y_true)
    return tf.reduce_mean(w * tf.square(abp - y_pred))


def mse_abp(y_true, y_pred):
    """Baseline MSE non pesata (ignora il canale dei pesi)."""
    abp, _ = _split(y_true)
    return tf.reduce_mean(tf.square(abp - y_pred))


def mae_abp(y_true, y_pred):
    """Metrica MAE in mmHg sull'onda ricostruita."""
    abp, _ = _split(y_true)
    return tf.reduce_mean(tf.abs(abp - y_pred))


# Mappa nome -> funzione, usata da train.py
LOSSES = {"pelf": pelf, "mse": mse_abp}
