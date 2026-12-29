"""Model klasifikasi dan metrik untuk pelatihan dan pengujian."""

import numpy as np


def confusion_matrix(y, pred):
    tn = int(np.sum((y == 0) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    tp = int(np.sum((y == 1) & (pred == 1)))
    return tn, fp, fn, tp


def bagi(a, b):
    return a / b if b != 0 else 0.0


def macro_f1(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred)
    f1_1 = bagi(2 * tp, 2 * tp + fp + fn)
    f1_0 = bagi(2 * tn, 2 * tn + fp + fn)
    return (f1_1 + f1_0) / 2


def evaluasi(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred)
    recall = bagi(tp, tp + fn)
    spesifisitas = bagi(tn, tn + fp)
    return {
        "Macro-F1": macro_f1(y, pred),
        "Akurasi": (tp + tn) / len(y),
        "Precision": bagi(tp, tp + fp),
        "Recall": recall,
        "Spesifisitas": spesifisitas,
        "F1 risiko": bagi(2 * tp, 2 * tp + fp + fn),
        "Balanced accuracy": (recall + spesifisitas) / 2,
    }


def latih_nb(X, y):
    model = {"var_max": X.var(axis=0).max()}
    for c in [0, 1]:
        Xc = X[y == c]
        model[c] = (len(Xc) / len(X), Xc.mean(axis=0), Xc.var(axis=0))
    return model


def skor_nb(model, X, smoothing):
    eps = max(smoothing * model["var_max"], np.finfo(float).eps)
    log_p = np.zeros((len(X), 2))
    for c in [0, 1]:
        prior, mu, var = model[c]
        var = var + eps
        log_pdf = -0.5 * (np.log(2 * np.pi * var) + (X - mu) ** 2 / var)
        log_p[:, c] = np.log(prior) + log_pdf.sum(axis=1)

    # dikurangi nilai maksimum dulu supaya exp tidak overflow
    p = np.exp(log_p - log_p.max(axis=1, keepdims=True))
    return p[:, 1] / p.sum(axis=1)


KOLOM_TUGAS = [0, 1, 5, 6]
KOLOM_AKTIVITAS = [2, 3, 4]


def hitung_jarak(A, B, metrik):
    total = np.zeros((len(A), len(B)))
    for j in range(A.shape[1]):
        selisih = A[:, j][:, None] - B[:, j][None, :]
        if metrik == "manhattan":
            total += np.abs(selisih)
        else:
            total += selisih * selisih
    return total


def ambil_k_terdekat(jarak, k):
    batas = np.partition(jarak, k - 1)[k - 1]
    kurang = np.where(jarak < batas)[0]
    sama = np.where(jarak == batas)[0][:k - len(kurang)]
    idx = np.concatenate([kurang, sama])
    return idx[np.argsort(jarak[idx], kind="stable")]


def cari_tetangga(X_latih, y_latih, X_baru, k, metrik, batch=64):
    latih_tugas = X_latih[:, KOLOM_TUGAS]
    latih_aktivitas = X_latih[:, KOLOM_AKTIVITAS]

    unik, asal = np.unique(X_baru, axis=0, return_inverse=True)
    asal = asal.ravel()
    pola, grup = np.unique(unik[:, KOLOM_TUGAS], axis=0, return_inverse=True)
    grup = grup.ravel()

    jarak_k = np.zeros((len(unik), k))
    label_k = np.zeros((len(unik), k), dtype=np.int8)
    n_awal = min(len(X_latih), max(k, 512))

    for g in range(len(pola)):
        jarak_tugas = hitung_jarak(pola[g:g + 1], latih_tugas, metrik)[0]
        awal = np.argpartition(jarak_tugas, n_awal - 1)[:n_awal]
        anggota = np.where(grup == g)[0]

        for i in range(0, len(anggota), batch):
            idx = anggota[i:i + batch]
            q = unik[idx][:, KOLOM_AKTIVITAS]

            d_awal = hitung_jarak(q, latih_aktivitas[awal], metrik) + jarak_tugas[awal]
            batas = np.partition(d_awal, k - 1, axis=1)[:, k - 1].max()

            kandidat = np.where(jarak_tugas <= batas)[0]
            d = hitung_jarak(q, latih_aktivitas[kandidat], metrik) + jarak_tugas[kandidat]
            for n in range(len(idx)):
                dekat = ambil_k_terdekat(d[n], k)
                jarak_k[idx[n]] = d[n][dekat]
                label_k[idx[n]] = y_latih[kandidat[dekat]]

    if metrik == "euclidean":
        jarak_k = np.sqrt(jarak_k)
    return jarak_k[asal], label_k[asal]


def skor_knn(jarak, label, k, voting):
    d = jarak[:, :k]
    v = label[:, :k]
    if voting == "uniform":
        return v.mean(axis=1)

    nol = d == 0
    w = 1 / np.where(nol, 1, d)
    w[nol] = 0
    ada_nol = nol.any(axis=1)
    w[ada_nol] = nol[ada_nol]
    return (w * v).sum(axis=1) / w.sum(axis=1)


def hitung_skor(nama, gen, nb, tetangga, X):
    # gen terakhir adalah ambang, tidak dipakai di sini
    if nama == "Naive Bayes":
        return skor_nb(nb, X, 10.0 ** gen[0])
    k, metrik, voting = gen[:3]
    jarak, label = tetangga[metrik]
    return skor_knn(jarak, label, k, voting)
