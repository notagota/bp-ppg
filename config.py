"""
Costanti condivise dalla pipeline BP (approccio De Palma, U-Net seq2seq).

Tutti i parametri che devono coincidere fra training (Python) e inferenza
on-device (Kotlin) sono raccolti qui per evitare derive fra i due mondi.
Vedi la "checklist di parita'" nello spec_CNN_pressione_PPG_DePalma.md.
"""

# --- Frequenza di lavoro (fissa in tutta la pipeline) ---
FS = 125  # Hz

# --- Simulazione acquisizione telefono (chiusura del gap di dominio 30->125) ---
# Il PPG di training viene degradato come il telefono: downsample a PHONE_FPS Hz
# e poi upsample lineare a FS Hz, cosi' il modello vede la stessa morfologia
# impoverita prodotta on-device da BpPreprocessor (resampleLinear 30->125).
# Solo il PPG di input e' degradato: l'ABP target resta a 125 Hz piena risoluzione.
# Mettere SIMULATE_PHONE=False per l'ablation (training su 125 Hz "puliti").
PHONE_FPS = 30
SIMULATE_PHONE = True

# --- Durata/lunghezza dei segmenti ---
# Lo spec fissa "8 s -> 1024 campioni". 1024 (potenza di 2) e' divisibile per il
# fattore di downsampling della U-Net (16) -> bottleneck pulito a 64 campioni.
# 1024 / 125 = ~8.19 s effettivi.
SEG_LEN = 1024

# --- Varianti dataset (riproduzione dell'ablation A1-A4 di De Palma) ---
# Ogni variante produce comunque SEG_LEN (1024) campioni in uscita. Due assi:
#   - durata: 8.192 s a 125 Hz nativi, oppure 30 s (la finestra da 30 s a 125 Hz
#     viene ricampionata a 1024 campioni -> fs effettiva ~34.13 Hz, come nel paper);
#   - input: solo PPG (1 canale) oppure PPG + PPG' + PPG'' (3 canali, le derivate).
# A1 = 8s/PPG (default, e' la variante allineata all'app on-device); A2 = 30s/PPG;
# A3 = 8s/PPG+derivate; A4 = 30s/PPG+derivate. De Palma trova A2 (30s solo-PPG) il
# migliore e nota che le derivate NON aiutano.
DATASETS = {
    "A1": {"seconds": SEG_LEN / FS, "derivatives": False},  # 8.192 s, 1 canale
    "A2": {"seconds": 30.0,         "derivatives": False},  # 30 s,    1 canale
    "A3": {"seconds": SEG_LEN / FS, "derivatives": True},   # 8.192 s, 3 canali
    "A4": {"seconds": 30.0,         "derivatives": True},   # 30 s,    3 canali
}
DATASET = "A1"  # variante di default (quella deployata on-device)

# Passo fra finestre consecutive (overlap). Per il TEST si usa non-overlap
# (stride = SEG_LEN) per non gonfiare le metriche con segmenti quasi uguali.
TRAIN_STRIDE = SEG_LEN // 2
TEST_STRIDE = SEG_LEN

# --- Banda del filtro (percorso PA) ---
# 0.5-8 Hz preserva la morfologia ABP (incl. incisura dicrota).
# NB: diversa dalla banda HR 0.8-2.6 Hz usata on-device da PpgProcessor.
BAND_LOW_HZ = 0.5
BAND_HIGH_HZ = 8.0
FILTER_ORDER = 2  # Butterworth 2 ordine (come SignalFilter.kt)

# --- Lowpass opzionale sull'ABP target (punto 3 De Palma, versione semplice) ---
# De Palma leviga l'ABP di riferimento (Yule-Walker 10° ordine, taglio 8 Hz). Qui si usa
# un lowpass Butterworth a fase zero (filtfilt) come stand-in semplice: toglie il rumore
# ad alta frequenza mantenendo forma e livello in mmHg, cosi' picchi (SBP) e minimi (DBP)
# del target sono piu' stabili. Opt-in e indipendente da PAPER_MODE: default False (ABP
# grezzo = comportamento on-device). Cambia SOLO il target di training, non tocca Kotlin.
ABP_LOWPASS = False
ABP_LOWPASS_HZ = 8.0
ABP_LOWPASS_ORDER = 4

# --- Range fisiologici per lo scarto dei segmenti (percorso on-device) ---
SBP_MIN, SBP_MAX = 80.0, 180.0
DBP_MIN, DBP_MAX = 50.0, 110.0

# --- Modalita' "paper" (riproduzione fedele De Palma) ---
# Attivata con --paper-mode in preprocessing.py / train.py; NON tocca il percorso
# on-device (default False ovunque). Vincola i campioni ABP a [60, 180] mmHg (il
# paper limita i valori ABP, non SBP/DBP separati) e usa batch 256 in training.
PAPER_ABP_MIN, PAPER_ABP_MAX = 60.0, 180.0
PAPER_BATCH = 256

# --- Peak/valley detection (deve combaciare con peaks.py e Kotlin) ---
# Distanza minima fra picchi: HR max ~3 Hz (180 bpm) -> FS/3 campioni.
MIN_PEAK_DIST = int(FS / 3.0)  # ~41 a 125 Hz

# --- Parametri PELF (Peak Enhancing Loss Function, De Palma et al. eq. 2-5) ---
# Peso per campione derivato DIRETTAMENTE dall'ABP di riferimento, senza rilevare
# picchi:  mu = media(ABP);  z_i = (ABP_i - mu)^2;  w_i = z_i + PELF_FLOOR*max(z).
# z e' massimo sui picchi sistolici E sui minimi diastolici (massimo scarto dalla
# media) e minimo a meta' pendenza; il pavimento (10% del max) evita peso nullo
# vicino alla media senza sopprimere l'apprendimento li'. Formula identica al paper.
PELF_FLOOR = 0.1

# --- Split inter-subject (per paziente, mai per segmento) ---
# Proporzioni 80/10/10 come De Palma et al. (150 pazienti MIMIC-III: 120 train,
# 15 val, 15 test scelti a caso per paziente).
SPLIT_TRAIN = 0.80
SPLIT_VAL = 0.10
SPLIT_TEST = 0.10
SPLIT_SEED = 42

# --- Normalizzazione PPG ---
# "zscore" (consigliato) oppure "minmax". L'ABP target NON viene normalizzato:
# l'output della rete e' direttamente in mmHg.
PPG_NORM = "zscore"

# --- Attivazione dei blocchi residui (ablation ReLU vs GeLU vs SiLU) ---
# "relu" (baseline De Palma) | "gelu" | "silu". La scelta finisce dentro il .tflite:
# nessun impatto su Kotlin/parita' on-device. Default "relu" = comportamento invariato.
ACTIVATION = "relu"
