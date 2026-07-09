"""
Estrazione e pre-processing delle coppie PPG-ABP a 125 Hz.

Passi (devono combaciare con BpPreprocessor.kt on-device, vedi checklist parita'):
  simulazione telefono (downsample 125->PHONE_FPS -> upsample lineare ->125) ->
  bandpass 0.5-8 Hz -> normalizzazione PPG (z-score) -> segmentazione 1024 campioni.
Solo il PPG di INPUT viene degradato: l'ABP target resta a 125 Hz piena risoluzione,
cosi' la rete impara a ricostruire l'onda vera dal segnale impoverito del telefono.
L'ABP target NON viene normalizzato (resta in mmHg): l'output della rete e' in mmHg.

Split INTER-SUBJECT: la divisione train/val/test avviene per paziente/record,
mai per segmento (no leakage).

Sorgente dati (scelta "da zero"): UCI "Cuff-Less Blood Pressure Estimation"
(Kachuee, derivato da MIMIC-II, gia a 125 Hz, PPG+ABP+ECG). In alternativa
MIMIC-III matched subset via wfdb (vero inter-subject con subject_id reali).
Vedi README.md per il download e i limiti.
"""

import glob
import os

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, filtfilt

import config
from peaks import sbp_dbp_from_abp


# ----------------------------------------------------------------------------
# Filtri e normalizzazione (parita' con SignalFilter/BpPreprocessor)
# ----------------------------------------------------------------------------
def bandpass(signal, fs=config.FS, low=config.BAND_LOW_HZ, high=config.BAND_HIGH_HZ,
             order=config.FILTER_ORDER):
    """Butterworth passa-banda a fase zero (filtfilt = forward-backward)."""
    nyq = 0.5 * fs
    b, a = butter(order, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, signal)


def lowpass_abp(signal, fs=config.FS, cutoff=config.ABP_LOWPASS_HZ,
                order=config.ABP_LOWPASS_ORDER):
    """Lowpass Butterworth a fase zero sull'ABP di riferimento (stand-in semplice del
    Yule-Walker 8 Hz di De Palma). Leviga il rumore ad alta frequenza mantenendo forma
    e livello in mmHg. Applicato all'intero segnale del record (meno artefatti ai bordi
    rispetto a filtrare ogni finestra da 1024)."""
    nyq = 0.5 * fs
    b, a = butter(order, cutoff / nyq, btype="low")
    return filtfilt(b, a, signal)


# ----------------------------------------------------------------------------
# Simulazione acquisizione telefono (chiusura del gap di dominio 30->125 Hz)
# ----------------------------------------------------------------------------
def _resample_linear(x, src_fs, dst_fs):
    """Interpolazione lineare 1D, identica a BpPreprocessor.resampleLinear (Kotlin).

    out_len = round(len*dst/src); il campione j legge la posizione j*src/dst nello
    spazio-indici della sorgente, con clamp all'ultimo valore oltre il bordo
    (np.interp clampa ai bordi esattamente come il ramo i>=size-1 del Kotlin).
    """
    x = np.asarray(x, dtype=float)
    if x.size < 2 or src_fs <= 0 or dst_fs <= 0:
        return x.copy()
    out_len = int(round(x.size * dst_fs / src_fs))
    pos = np.arange(out_len) * (src_fs / dst_fs)
    return np.interp(pos, np.arange(x.size), x)


def _resample_to(x, n):
    """Ricampiona linearmente x a esattamente n campioni.

    Usato dalle varianti 30 s (A2/A4): la finestra da 30 s a 125 Hz (3750 campioni)
    viene portata a SEG_LEN=1024 -> fs effettiva ~34.13 Hz, come nel paper De Palma.
    """
    x = np.asarray(x, dtype=float)
    if x.size == n:
        return x
    if x.size < 2:
        return np.full(n, x[0] if x.size else 0.0)
    return np.interp(np.linspace(0.0, 1.0, n), np.linspace(0.0, 1.0, x.size), x)


def _derivatives(ppg_norm):
    """PPG' e PPG'' (derivata prima e seconda), ognuna ri-normalizzata z-score.

    Canali aggiuntivi delle varianti A3/A4. Le derivate enfatizzano i punti di
    massima pendenza (salita sistolica), informazione usata da De Palma.
    """
    d1 = np.gradient(ppg_norm)
    d2 = np.gradient(d1)
    return normalize_ppg(d1), normalize_ppg(d2)


def simulate_phone_ppg(ppg, native_fs=config.FS, cam_fps=config.PHONE_FPS):
    """Degrada un PPG a native_fs Hz come l'acquisizione del telefono:
    downsample a cam_fps (~30 Hz) -> upsample lineare a native_fs (come on-device).

    Riproduce la perdita di morfologia fine e gli artefatti dell'interpolazione
    lineare che il modello vede in app. Ritorna un array della STESSA lunghezza
    dell'input (allineato sample-by-sample con l'ABP target).
    """
    ppg = np.asarray(ppg, dtype=float)
    if ppg.size < 2:
        return ppg.copy()
    low = _resample_linear(ppg, native_fs, cam_fps)   # 125 -> 30
    high = _resample_linear(low, cam_fps, native_fs)  # 30  -> 125
    out = np.empty(ppg.size, dtype=float)
    n = min(high.size, ppg.size)
    out[:n] = high[:n]
    if n < ppg.size:
        out[n:] = high[-1]  # pad finale: l'arrotondamento puo' lasciare 1-2 campioni
    return out


def normalize_ppg(seg, mode=config.PPG_NORM):
    """Normalizza un segmento PPG (z-score o min-max). Per-segmento."""
    seg = np.asarray(seg, dtype=float)
    if mode == "zscore":
        sd = seg.std()
        return (seg - seg.mean()) / sd if sd > 1e-8 else seg - seg.mean()
    # minmax in [0, 1]
    rng = seg.max() - seg.min()
    return (seg - seg.min()) / rng if rng > 1e-8 else seg - seg.min()


# ----------------------------------------------------------------------------
# Pesi PELF (De Palma et al., eq. 2-5): scarto quadratico dell'ABP dalla sua
# media, con un pavimento del 10% del massimo. Alto sui picchi sistolici e sui
# minimi diastolici, senza rilevamento di picchi.
# ----------------------------------------------------------------------------
def pelf_weights(abp, floor=config.PELF_FLOOR):
    """Vettore di pesi per campione secondo la PELF del paper.

    mu = media(ABP);  z_i = (ABP_i - mu)^2;  w_i = z_i + floor*max(z).
    z e' massimo dove |ABP - mu| e' grande (picchi sistolici e minimi diastolici)
    e minimo a meta' pendenza; il pavimento (floor*max, 10%) evita che il peso si
    annulli vicino alla media. Il peso segue con continuita' la sagoma dell'onda,
    senza find_peaks: e' la formulazione esatta di De Palma et al.
    """
    abp = np.asarray(abp, dtype=float)
    z = (abp - abp.mean()) ** 2
    w = z + floor * z.max()
    return w.astype(np.float32)


# ----------------------------------------------------------------------------
# Qualita' del segmento
# ----------------------------------------------------------------------------
def segment_ok(ppg_seg, abp_seg, min_dist=config.MIN_PEAK_DIST, paper_mode=False):
    """Scarta segmenti con NaN, piatti, o con ABP fuori range fisiologico.

    paper_mode=False (on-device): SBP entro SBP_MIN..SBP_MAX e DBP entro
    DBP_MIN..DBP_MAX. paper_mode=True (riproduzione De Palma): tutti i campioni
    ABP in [PAPER_ABP_MIN, PAPER_ABP_MAX] = [60, 180] mmHg (il paper vincola i
    valori ABP, non SBP/DBP separati).
    """
    if not (np.all(np.isfinite(ppg_seg)) and np.all(np.isfinite(abp_seg))):
        return False
    if ppg_seg.std() < 1e-6 or abp_seg.std() < 1e-6:
        return False
    sbp, dbp = sbp_dbp_from_abp(abp_seg, min_dist)
    if sbp <= dbp:
        return False
    if paper_mode:
        return (config.PAPER_ABP_MIN <= float(abp_seg.min()) and
                float(abp_seg.max()) <= config.PAPER_ABP_MAX)
    if not (config.SBP_MIN <= sbp <= config.SBP_MAX):
        return False
    if not (config.DBP_MIN <= dbp <= config.DBP_MAX):
        return False
    return True


# ----------------------------------------------------------------------------
# Segmentazione di un record (un paziente) in finestre fisse
# ----------------------------------------------------------------------------
def segment_record(ppg, abp, seconds, derivatives, stride_native,
                   simulate_phone=config.SIMULATE_PHONE, paper_mode=False,
                   abp_lowpass=config.ABP_LOWPASS):
    """Genera coppie (X, Y=[abp_mmHg, w]) dai segnali continui di un record.

    - `seconds`: durata della finestra (8.192 s per A1/A3, 30 s per A2/A4). La
      finestra nativa e' round(seconds*FS) campioni; se != SEG_LEN viene ricampionata
      a SEG_LEN (varianti 30 s -> ~34.13 Hz).
    - `derivatives`: se True l'ingresso ha 3 canali (PPG, PPG', PPG''); altrimenti 1.
    - `stride_native`: passo fra finestre in campioni a 125 Hz.
    - `paper_mode`: usa il vincolo ABP 60-180 mmHg di De Palma (vedi segment_ok).
    - `abp_lowpass`: se True leviga l'ABP di riferimento con un lowpass 8 Hz (una volta
      sull'intero record, prima della segmentazione); default False (ABP grezzo).
    Se simulate_phone, il PPG viene prima degradato a PHONE_FPS e riportato a FS
    (come on-device, PRIMA del bandpass). L'ABP target resta in mmHg (non normalizzato).
    """
    seg_len = config.SEG_LEN
    win = int(round(seconds * config.FS))
    min_dist = max(1, int((seg_len / seconds) / 3.0))  # fs effettiva / 3 (int, come config)
    n_ch = 3 if derivatives else 1

    ppg_in = simulate_phone_ppg(ppg) if simulate_phone else np.asarray(ppg, dtype=float)
    ppg_f = bandpass(ppg_in)
    abp_src = lowpass_abp(abp) if abp_lowpass else np.asarray(abp, dtype=float)
    xs, ys = [], []
    for start in range(0, len(ppg_f) - win + 1, stride_native):
        ppg_w = ppg_f[start:start + win]
        abp_w = np.asarray(abp_src[start:start + win], dtype=float)  # ABP (eventualmente levigato), mmHg
        if win != seg_len:                       # varianti 30 s: porta a 1024 campioni
            ppg_w = _resample_to(ppg_w, seg_len)
            abp_w = _resample_to(abp_w, seg_len)
        if not segment_ok(ppg_w, abp_w, min_dist, paper_mode=paper_mode):
            continue
        x = normalize_ppg(ppg_w)                 # (seg_len,)
        if derivatives:
            d1, d2 = _derivatives(x)
            xseg = np.stack([x, d1, d2], axis=-1)  # (seg_len, 3)
        else:
            xseg = x[..., None]                    # (seg_len, 1)
        w = pelf_weights(abp_w)
        xs.append(xseg.astype(np.float32))
        ys.append(np.stack([abp_w.astype(np.float32), w], axis=-1))  # (seg_len, 2)
    if not xs:
        return (np.empty((0, seg_len, n_ch), np.float32),
                np.empty((0, seg_len, 2), np.float32))
    return np.asarray(xs), np.asarray(ys)          # (N, seg_len, n_ch), (N, seg_len, 2)


# ----------------------------------------------------------------------------
# Loader dati (UCI .mat). subject_id = nome record (proxy: l'UCI non espone
# il paziente; per il VERO inter-subject usare MIMIC-III via wfdb).
# ----------------------------------------------------------------------------
def _channels_first(rec):
    """Riporta un record a (canali, lunghezza): l'asse corto (2-3) sono i canali.

    Gestisce sia l'orientamento di scipy.loadmat (gia' canali x lunghezza) sia
    quello trasposto di h5py (v7.3). Robusto se length >> canali (sempre vero qui).
    """
    rec = np.asarray(rec, dtype=float)
    if rec.ndim != 2:
        return None
    if rec.shape[0] > rec.shape[1]:
        rec = rec.T
    return rec


def _load_records(path):
    """Carica le celle di un .mat UCI, sia v5/v7 (scipy) sia v7.3 (HDF5/h5py)."""
    try:
        mat = loadmat(path)
        key = next((k for k in mat if not k.startswith("__")), None)
        return [np.asarray(c) for c in mat[key][0]]
    except NotImplementedError:
        # MATLAB v7.3 = HDF5: cell array di riferimenti, matrici trasposte.
        import h5py
        out = []
        with h5py.File(path, "r") as f:
            key = next(k for k in f.keys() if not k.startswith("#"))
            for ref in np.asarray(f[key]).ravel():
                out.append(np.array(f[ref]))
        return out


def iter_records_uci(data_dir):
    """Itera (subject_id, ppg, abp) dai file Part_*.mat dell'UCI dataset.

    Ogni cella e' una matrice con riga PPG e riga ABP a 125 Hz (struttura UCI
    [PPG; ABP; ECG]). L'orientamento viene normalizzato da `_channels_first`, cosi'
    funziona sia col formato scipy sia col v7.3 letto via h5py.
    """
    for path in sorted(glob.glob(os.path.join(data_dir, "*.mat"))):
        base = os.path.splitext(os.path.basename(path))[0]
        for i, rec in enumerate(_load_records(path)):
            rec = _channels_first(rec)
            if rec is None or rec.shape[0] < 2:
                continue
            ppg, abp = rec[0], rec[1]
            yield f"{base}_{i}", ppg, abp


# ----------------------------------------------------------------------------
# Loader MIMIC-III (matched subset, via wfdb). VERO inter-subject: subject_id =
# cartella paziente (pXXNNNN), cosi' tutti i record di un paziente restano nello
# stesso split. E' la sorgente usata da De Palma. Streaming da PhysioNet: non
# serve scaricare il dataset intero. Canali PLETH (PPG) e ABP/ART a 125 Hz.
# ----------------------------------------------------------------------------
_PHYSIONET = "https://physionet.org/files"


def _mimic3_subject_records(base_url, subj):
    """Nomi dei record master (multi-segmento) di un paziente, dal file RECORDS."""
    import urllib.request
    with urllib.request.urlopen(f"{base_url}/{subj}/RECORDS", timeout=30) as r:
        names = [ln.strip() for ln in r.read().decode().splitlines() if ln.strip()]
    # I master contengono la data (hanno '-'); i segmenti sono NNNN_NNNN (solo '_').
    masters = [n for n in names if "-" in n]
    return masters or names


def _pick_channel(sig_names, candidates):
    up = [s.upper() for s in sig_names]
    for c in candidates:
        if c in up:
            return up.index(c)
    return None


def _mimic3_read_ppg_abp(db, ver, subj, rec_name, max_minutes):
    """Legge PLETH+ABP di un record multi-segmento (m2s), a 125 Hz, in unita' fisiche.

    ABP in mmHg (come si aspetta la pipeline), PPG in unita' arbitrarie (poi z-score).
    Ritorna (None, None) se il record non ha entrambi i canali.
    """
    import wfdb
    pn_dir = f"{db}/{ver}/{subj}"
    mh = wfdb.rdheader(rec_name, pn_dir=pn_dir)  # MultiRecord: sig_len e fs totali
    fs = int(round(mh.fs))
    sampto = mh.sig_len
    if max_minutes and mh.sig_len:
        sampto = min(mh.sig_len, int(max_minutes * 60 * fs))
    rec = wfdb.rdrecord(rec_name, pn_dir=pn_dir, sampto=sampto)  # m2s=True di default
    ip = _pick_channel(rec.sig_name, ["PLETH"])
    ia = _pick_channel(rec.sig_name, ["ABP", "ART", "ABP1", "ARTERIAL"])
    if ip is None or ia is None:
        return None, None
    ppg = np.asarray(rec.p_signal[:, ip], dtype=float)
    abp = np.asarray(rec.p_signal[:, ia], dtype=float)
    if fs != config.FS:  # MIMIC-III e' a 125 Hz, ma per sicurezza riporta a config.FS
        ppg = _resample_linear(ppg, fs, config.FS)
        abp = _resample_linear(abp, fs, config.FS)
    return ppg, abp


def iter_records_mimic3(n_subjects=15, max_records_per_subject=1, max_minutes=10.0,
                        db="mimic3wdb-matched", ver="1.0", seed=config.SPLIT_SEED,
                        verbose=True):
    """Itera (subject_id, ppg, abp) dal MIMIC-III Waveform matched subset via wfdb.

    n_subjects = pazienti con dati usabili da restituire (i pazienti senza PLETH+ABP
    vengono saltati e non contano). subject_id = pXXNNNN: lo split inter-subject in
    `split_subjects` raggruppa cosi' tutti i record di uno stesso paziente.
    """
    import wfdb
    base_url = f"{_PHYSIONET}/{db}/{ver}"
    subjects = wfdb.get_record_list(db)  # es. 'p00/p000020/'
    seen, subj_dirs = set(), []
    for s in subjects:
        parts = s.strip("/").split("/")
        if len(parts) >= 2:
            d = f"{parts[0]}/{parts[1]}"
            if d not in seen:
                seen.add(d)
                subj_dirs.append(d)
    np.random.default_rng(seed).shuffle(subj_dirs)

    used = 0
    for subj in subj_dirs:
        if used >= n_subjects:
            break
        sid = subj.split("/")[1]  # pXXNNNN
        try:
            masters = _mimic3_subject_records(base_url, subj)
        except Exception as e:  # noqa: BLE001 (rete: salta e prosegui)
            if verbose:
                print(f"  [skip] {sid}: RECORDS non leggibile ({e})")
            continue
        got_any = False
        for rec_name in masters[:max_records_per_subject]:
            try:
                ppg, abp = _mimic3_read_ppg_abp(db, ver, subj, rec_name, max_minutes)
            except Exception as e:  # noqa: BLE001
                if verbose:
                    print(f"  [skip] {sid}/{rec_name}: {e}")
                continue
            if ppg is None:
                continue
            got_any = True
            if verbose:
                print(f"  [ok]   {sid}/{rec_name}: {len(ppg)} campioni")
            yield sid, ppg, abp
        if got_any:
            used += 1
    if verbose:
        print(f"MIMIC-III: {used} pazienti usabili restituiti.")


# ----------------------------------------------------------------------------
# Split inter-subject e costruzione del dataset
# ----------------------------------------------------------------------------
def split_subjects(subject_ids):
    rng = np.random.default_rng(config.SPLIT_SEED)
    ids = np.array(sorted(set(subject_ids)))
    rng.shuffle(ids)
    n = len(ids)
    n_tr = int(round(config.SPLIT_TRAIN * n))
    n_va = int(round(config.SPLIT_VAL * n))
    return set(ids[:n_tr]), set(ids[n_tr:n_tr + n_va]), set(ids[n_tr + n_va:])


def build_dataset(records, dataset=config.DATASET, simulate_phone=config.SIMULATE_PHONE,
                  paper_mode=False, abp_lowpass=config.ABP_LOWPASS):
    """records: iterabile di (subject_id, ppg, abp). `dataset` in {A1,A2,A3,A4}.

    Ritorna (dict split -> (X, Y), meta). Lo split e' per paziente (inter-subject).
    Overlap in training: 50% di default (nostra augmentation); in paper_mode niente
    overlap ("all segments" contigui, come De Palma). Val/test sempre senza overlap.
    `abp_lowpass`: se True leviga l'ABP target con un lowpass 8 Hz (opt-in, punto 3).
    """
    spec = config.DATASETS[dataset]
    seconds, derivatives = spec["seconds"], spec["derivatives"]
    win = int(round(seconds * config.FS))
    train_stride = win if paper_mode else max(1, win // 2)  # paper: no overlap
    test_stride = win                 # niente overlap in val/test
    n_ch = 3 if derivatives else 1
    eff_fs = config.SEG_LEN / seconds
    min_dist = max(1, int(eff_fs / 3.0))  # int come config.MIN_PEAK_DIST (A1 -> 41)

    records = list(records)
    tr_ids, va_ids, te_ids = split_subjects([sid for sid, _, _ in records])
    buckets = {"train": ([], []), "val": ([], []), "test": ([], [])}
    for sid, ppg, abp in records:
        if sid in tr_ids:
            split, stride = "train", train_stride
        elif sid in va_ids:
            split, stride = "val", test_stride
        else:
            split, stride = "test", test_stride
        X, Y = segment_record(ppg, abp, seconds, derivatives, stride, simulate_phone,
                              paper_mode=paper_mode, abp_lowpass=abp_lowpass)
        if len(X):
            buckets[split][0].append(X)
            buckets[split][1].append(Y)
    out = {}
    for split, (xs, ys) in buckets.items():
        if xs:
            out[split] = (np.concatenate(xs), np.concatenate(ys))
        else:
            out[split] = (np.empty((0, config.SEG_LEN, n_ch), np.float32),
                          np.empty((0, config.SEG_LEN, 2), np.float32))
    meta = {"dataset": dataset, "fs": float(eff_fs), "min_dist": int(min_dist),
            "channels": n_ch, "seconds": float(seconds), "derivatives": derivatives,
            "paper_mode": bool(paper_mode), "abp_lowpass": bool(abp_lowpass)}
    return out, meta


def save_dataset(data, out_dir, meta):
    os.makedirs(out_dir, exist_ok=True)
    for split, (X, Y) in data.items():
        np.savez_compressed(os.path.join(out_dir, f"{split}.npz"),
                            X=X, Y=Y, fs=meta["fs"], min_dist=meta["min_dist"])
        print(f"  {split}: X={X.shape}  Y={Y.shape}")


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Pre-processing PPG-ABP -> segmenti")
    ap.add_argument("--source", choices=["uci", "mimic3"], default="uci",
                    help="sorgente dati: file .mat UCI (default) o MIMIC-III via wfdb")
    ap.add_argument("--data-dir", help="cartella con i .mat UCI (solo --source uci)")
    ap.add_argument("--n-subjects", type=int, default=15,
                    help="MIMIC-III: numero di pazienti usabili da scaricare")
    ap.add_argument("--max-min", type=float, default=10.0,
                    help="MIMIC-III: minuti max letti per record")
    ap.add_argument("--out-dir", default="data", help="cartella di output .npz")
    ap.add_argument("--dataset", choices=list(config.DATASETS), default=config.DATASET,
                    help="variante De Palma: A1=8s/PPG, A2=30s/PPG, A3=8s+derivate, A4=30s+derivate")
    ap.add_argument("--no-degrade", action="store_true",
                    help="NON simulare il telefono (ablation / confronto col paper su 125 Hz puliti)")
    ap.add_argument("--paper-mode", action="store_true",
                    help="riproduzione fedele De Palma: no degrade telefono, no overlap "
                         "in training, ABP vincolato a 60-180 mmHg (NON tocca l'on-device)")
    ap.add_argument("--abp-lowpass", action="store_true",
                    help="leviga l'ABP target con un lowpass 8 Hz (punto 3 De Palma, "
                         "versione semplice; opt-in, indipendente da --paper-mode)")
    args = ap.parse_args()

    paper_mode = args.paper_mode
    abp_lowpass = args.abp_lowpass or config.ABP_LOWPASS
    # In modalita' paper il telefono NON viene simulato (125 Hz puliti, come nel paper).
    simulate = config.SIMULATE_PHONE and not args.no_degrade and not paper_mode
    if args.source == "mimic3":
        print(f"Scarico {args.n_subjects} pazienti da MIMIC-III via wfdb "
              f"(simula telefono {config.PHONE_FPS} Hz: {simulate}, paper_mode={paper_mode}, "
              f"abp_lowpass={abp_lowpass}) ...")
        records = iter_records_mimic3(n_subjects=args.n_subjects, max_minutes=args.max_min)
    else:
        assert args.data_dir, "--source uci richiede --data-dir"
        print(f"Carico record da {args.data_dir} ... "
              f"(simula telefono {config.PHONE_FPS} Hz: {simulate}, paper_mode={paper_mode}, "
              f"abp_lowpass={abp_lowpass})")
        records = iter_records_uci(args.data_dir)
    ds, meta = build_dataset(records, dataset=args.dataset, simulate_phone=simulate,
                             paper_mode=paper_mode, abp_lowpass=abp_lowpass)
    print(f"Salvo dataset {args.dataset} in {args.out_dir} "
          f"(canali={meta['channels']}, fs eff.={meta['fs']:.2f} Hz, paper_mode={paper_mode}, "
          f"abp_lowpass={abp_lowpass}):")
    save_dataset(ds, args.out_dir, meta)


if __name__ == "__main__":
    main()
