"""
Rilevamento di picchi e minimi, equivalente numerico di
PpgProcessor.findPeaks (Kotlin): massimo locale + distanza minima.

La stessa logica viene usata sia in losses.py (per i pesi PELF) sia in
evaluate.py (per estrarre SBP/DBP) sia replicata in AbpReconstructor.kt:
deve restare numericamente identica per non introdurre derive nelle metriche.
"""

import numpy as np

from config import MIN_PEAK_DIST


def find_peaks(signal, min_dist=MIN_PEAK_DIST):
    """Indici dei massimi locali con distanza minima `min_dist` campioni.

    Greedy come la versione Kotlin: scorre da sinistra, accetta un massimo
    locale solo se dista almeno `min_dist` dall'ultimo accettato.
    """
    peaks = []
    for i in range(1, len(signal) - 1):
        if signal[i] > signal[i - 1] and signal[i] > signal[i + 1]:
            if not peaks or (i - peaks[-1]) >= min_dist:
                peaks.append(i)
    return np.asarray(peaks, dtype=int)


def find_valleys(signal, min_dist=MIN_PEAK_DIST):
    """Indici dei minimi locali: i picchi del segnale negato."""
    return find_peaks(-np.asarray(signal, dtype=float), min_dist)


def sbp_dbp_from_abp(abp, min_dist=MIN_PEAK_DIST):
    """Ricava (SBP, DBP) da un'onda ABP in mmHg.

    SBP = media dei picchi sistolici, DBP = media dei minimi diastolici
    (non singolo max/min, come da spec sezione 5). Se non si trovano abbastanza
    picchi/minimi, ripiega su max/min globali.
    """
    abp = np.asarray(abp, dtype=float)
    pk = find_peaks(abp, min_dist)
    vl = find_valleys(abp, min_dist)
    sbp = float(np.mean(abp[pk])) if len(pk) else float(np.max(abp))
    dbp = float(np.mean(abp[vl])) if len(vl) else float(np.min(abp))
    return sbp, dbp
