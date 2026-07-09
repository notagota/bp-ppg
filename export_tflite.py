"""
Conversione del modello Keras in TensorFlow Lite (bp_model.tflite).

Verifica le shape I/O attese [1, seg_len, 1] -> [1, seg_len, 1] e copia il file
nella cartella assets dell'app Android.

Esempio:
  python export_tflite.py --model checkpoints/unet_pelf_1024.keras --float16
"""

import argparse
import os
import shutil

import numpy as np
import tensorflow as tf

# Percorso assets dell'app (relativo a questo file: ../../app/src/main/assets)
ASSETS_DIR = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "..", "app", "src", "main", "assets"))


def main():
    ap = argparse.ArgumentParser(description="Export Keras -> TFLite")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="bp_model.tflite")
    ap.add_argument("--float16", action="store_true", help="quantizzazione float16")
    ap.add_argument("--copy-to-assets", action="store_true",
                    help="copia anche in app/src/main/assets/")
    args = ap.parse_args()

    model = tf.keras.models.load_model(args.model, compile=False)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    if args.float16:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
    tflite = converter.convert()
    with open(args.out, "wb") as f:
        f.write(tflite)
    print(f"Scritto {args.out} ({len(tflite) / 1024:.0f} KB)")

    # --- Verifica shape I/O ---
    interp = tf.lite.Interpreter(model_content=tflite)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    print(f"Input  shape: {inp['shape']}  dtype: {inp['dtype']}")
    print(f"Output shape: {out['shape']}  dtype: {out['dtype']}")
    seg_len = int(inp["shape"][1])
    n_ch = int(inp["shape"][2])
    interp.set_tensor(inp["index"], np.zeros((1, seg_len, n_ch), np.float32))
    interp.invoke()
    print(f"Inferenza di prova OK, output: {interp.get_tensor(out['index']).shape}")
    if n_ch != 1:
        print(f"ATTENZIONE: input a {n_ch} canali (variante con derivate, A3/A4). "
              "AbpReconstructor on-device si aspetta 1 canale: questo modello NON e' "
              "deployabile senza modifiche a BpPreprocessor. Per l'app usare A1 (o A2).")

    if args.copy_to_assets:
        os.makedirs(ASSETS_DIR, exist_ok=True)
        dst = os.path.join(ASSETS_DIR, "bp_model.tflite")
        shutil.copy(args.out, dst)
        print(f"Copiato in {dst}")


if __name__ == "__main__":
    main()
