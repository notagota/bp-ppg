# bp_ppg — stima ABP da PPG (Residual U-Net 1D, approccio De Palma)

Pipeline di training offline che produce `bp_model.tflite`, usato on-device dall'app
Android per stimare la pressione arteriosa dal PPG della camera.

Approccio congelato (vedi `../spec_CNN_pressione_PPG_DePalma.md`):
Residual U-Net 1D seq2seq PPG -> onda ABP, loss PELF, 125 Hz, segmenti da 1024 campioni
(~8.19 s), split inter-subject. SBP/DBP si ricavano a valle (picchi/minimi dell'onda).

## Frequenza e parita' di pre-processing
Tutta la pipeline lavora a **125 Hz**. I passi di pre-processing (banda 0.5-8 Hz,
z-score del PPG, ABP lasciato in mmHg, segmento 1024) devono coincidere con
`BpPreprocessor.kt` on-device. Le costanti stanno in `config.py`.

## Dataset
Scelta pratica "da zero": **UCI "Cuff-Less Blood Pressure Estimation"** (Kachuee),
derivato da MIMIC-II, gia a 125 Hz con PPG+ABP+ECG. Scaricare i file `Part_*.mat` e
passarli a `preprocessing.py --data-dir`.

Limite noto: l'UCI non espone l'ID paziente, quindi lo split inter-subject usa il
singolo record come proxy del paziente. Per un **vero** inter-subject usare il
MIMIC-III matched subset via `wfdb` e adattare `iter_records_*` con i subject_id reali.

## Ordine di esecuzione
```
pip install -r requirements.txt
python preprocessing.py --data-dir <cartella_mat> --out-dir data --dataset A1  # -> data/{train,val,test}.npz
python train.py --data-dir data --loss pelf --dataset A1 --epochs 50           # GPU
python train.py --data-dir data --loss mse  --dataset A1 --epochs 50           # baseline confronto
python evaluate.py --data-dir data --models checkpoints/unet_pelf_relu_A1.keras \
                                            checkpoints/unet_mse_relu_A1.keras
python export_tflite.py --model checkpoints/unet_pelf_relu_A1.keras --copy-to-assets
```

## Varianti dataset (ablation De Palma A1-A4)
`--dataset` seleziona la variante (default A1); tutte producono 1024 campioni in uscita:
- **A1** = 8,192 s, solo PPG (1 canale). E' la variante allineata all'app on-device.
- **A2** = 30 s, solo PPG (finestra ricampionata a 1024 campioni, ~34,13 Hz). La migliore nel paper.
- **A3** = 8,192 s, PPG + PPG' + PPG'' (3 canali, le derivate).
- **A4** = 30 s, PPG + PPG' + PPG'' (3 canali).

Passare lo stesso `--dataset` a `preprocessing.py`, `train.py` (e usarlo nel nome del
checkpoint `unet_{loss}_{act}_{dataset}.keras`). Il modello, `evaluate.py` e la fs per
i picchi si adattano da soli ai canali/durata (i metadati stanno nel `.npz`).
Solo A1 (1 canale, 1024@125 Hz) e' deployabile on-device senza modifiche a `BpPreprocessor`.
Per un confronto equo col paper aggiungere `--no-degrade` (125 Hz puliti, niente telefono).

## Moduli
- `config.py` — costanti condivise (FS, SEG_LEN, banda, range, PELF, split).
- `peaks.py` — peak/valley detection (equivalente a `PpgProcessor.findPeaks`).
- `preprocessing.py` — filtro, normalizzazione, segmentazione, pesi PELF, split inter-subject.
- `model.py` — Residual U-Net 1D.
- `losses.py` — PELF + baseline MSE (target impacchettato `[abp, w]`).
- `train.py` — addestramento + checkpoint best.
- `evaluate.py` — RMSE/MAE SBP e DBP, confronto modelli.
- `export_tflite.py` — conversione a `bp_model.tflite` (+ copia in assets).

## Limiti (per la tesi)
Errori di letteratura spesso superiori agli standard clinici; perdita di morfologia
nello scarto 30 fps -> 125 Hz (upsampling on-device); approccio inter-subject piu' severo.
L'app e' un dimostratore didattico, **non un dispositivo medico**.
