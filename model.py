"""
Residual U-Net 1D: mappa un segmento PPG sull'intera onda ABP (seq2seq).

Input  (seg_len, 1)  PPG normalizzato
Output (seg_len, 1)  ABP ricostruito in mmHg (attivazione lineare)
"""

from tensorflow.keras import layers, models

import config


def _act(name):
    """Layer di attivazione per i blocchi residui (ablation ReLU/GeLU/SiLU).

    Nuova istanza a ogni chiamata (mai riusare lo stesso layer -> niente pesi/nomi
    condivisi). GeLU/SiLU sono lisce: possibili ricostruzioni ABP piu' morbide.
    """
    name = (name or "relu").lower()
    if name == "relu":
        return layers.ReLU()
    if name in ("gelu", "silu"):  # "silu" = swish = x*sigmoid(x)
        return layers.Activation(name)
    raise ValueError(f"ACTIVATION sconosciuta: {name!r} (usa relu|gelu|silu)")


def res_block(x, filters, activation=config.ACTIVATION):
    """Blocco residuo: Conv-BN-Act x2 con skip additivo (schema dello spec)."""
    s = x
    x = layers.Conv1D(filters, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = _act(activation)(x)
    x = layers.Conv1D(filters, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    if s.shape[-1] != filters:
        s = layers.Conv1D(filters, 1, padding="same")(s)  # adatta i canali
    return _act(activation)(layers.Add()([x, s]))


def build_unet(seg_len=config.SEG_LEN, base_filters=16, depth=4,
               activation=config.ACTIVATION, in_channels=1):
    """Encoder-decoder fully-convolutional con skip-connection simmetriche.

    Con depth=4 e seg_len=1024: 1024->512->256->128->64 (bottleneck) e ritorno.
    `activation` sceglie l'attivazione interna ai blocchi residui (relu|gelu|silu).
    `in_channels`: 1 (solo PPG, A1/A2) o 3 (PPG + PPG' + PPG'', A3/A4). L'uscita
    resta a 1 canale (l'onda ABP in mmHg).
    """
    inp = layers.Input(shape=(seg_len, in_channels))
    x = inp
    skips = []
    # --- Encoder ---
    for d in range(depth):
        f = base_filters * (2 ** d)
        x = res_block(x, f, activation)
        skips.append(x)
        x = layers.MaxPooling1D(2)(x)
    # --- Bottleneck ---
    x = res_block(x, base_filters * (2 ** depth), activation)
    # --- Decoder ---
    for d in reversed(range(depth)):
        f = base_filters * (2 ** d)
        x = layers.UpSampling1D(2)(x)
        x = layers.Concatenate()([x, skips[d]])
        x = res_block(x, f, activation)
    out = layers.Conv1D(1, 1, activation="linear")(x)  # ABP in mmHg
    return models.Model(inp, out, name="ResUNet1D_ABP")


if __name__ == "__main__":
    build_unet().summary()
