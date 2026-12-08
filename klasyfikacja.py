# Autor: Maciej Grochowski, nr albumu 66190

"""Porównanie klasyfikatorów dla zbioru breast_cancer ze scikit-learn.

Uruchomienie z samym plikiem (Python 3.11+):
    python -m pip install numpy scikit-learn matplotlib
    python .\\klasyfikacja.py
    
Uruchomienie używając pliku requirements.txt z repozytorium projektu na GitHubie:
    python -m pip install -r .\\requirements.txt
    python .\\klasyfikacja.py

Pełny projekt (README.md, README.txt, requirements.txt, wykresy i wyniki CSV):
https://github.com/MacieyUBB/Nauka-o-danych-zad-4

Nie jest wymagany plik requirements.txt ani osobne pobieranie zbioru danych.
Wykresy i pliki CSV są zapisywane obok skryptu.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


SEED = 42
TEST_SIZE = 0.2
KATALOG_PROJEKTU = Path(__file__).resolve().parent
KATALOG_WYKRESOW = KATALOG_PROJEKTU / "wykresy"
NAZWA_KLAS = {0: "złośliwy", 1: "łagodny"}
SCORER_ZLOSLIWY_F1 = make_scorer(f1_score, pos_label=0, zero_division=0)


def zapisz_csv(sciezka: Path, naglowki: list[str], wiersze: list[list[object]]) -> None:
    with sciezka.open("w", newline="", encoding="utf-8-sig") as plik:
        zapis = csv.writer(plik)
        zapis.writerow(naglowki)
        zapis.writerows(wiersze)


def prawdopodobienstwo_klasy(model: object, X: np.ndarray, klasa: int) -> np.ndarray:
    """Zwraca kolumnę predict_proba odpowiadającą wskazanej etykiecie."""
    klasy = model.classes_
    indeks = int(np.flatnonzero(klasy == klasa)[0])
    return model.predict_proba(X)[:, indeks]


def oblicz_metryki(
    y_rzeczywiste: np.ndarray,
    predykcje: np.ndarray,
    prawdopodobienstwo_zlosliwego: np.ndarray,
) -> dict[str, float]:
    """Zwraca metryki standardowe dla klasy 1 i czułość klasy złośliwej (0)."""
    return {
        "accuracy": float(accuracy_score(y_rzeczywiste, predykcje)),
        "precision_klasa_1_lagodny": float(
            precision_score(y_rzeczywiste, predykcje, zero_division=0)
        ),
        "recall_klasa_1_lagodny": float(
            recall_score(y_rzeczywiste, predykcje, zero_division=0)
        ),
        "f1_klasa_1_lagodny": float(
            f1_score(y_rzeczywiste, predykcje, zero_division=0)
        ),
        "auc_klasa_0_zlosliwy": float(
            roc_auc_score(y_rzeczywiste == 0, prawdopodobienstwo_zlosliwego)
        ),
        "precision_klasa_0_zlosliwy": float(
            precision_score(y_rzeczywiste, predykcje, pos_label=0, zero_division=0)
        ),
        "recall_klasa_0_zlosliwy": float(
            recall_score(y_rzeczywiste, predykcje, pos_label=0, zero_division=0)
        ),
        "f1_klasa_0_zlosliwy": float(
            f1_score(y_rzeczywiste, predykcje, pos_label=0, zero_division=0)
        ),
    }


def ocen_model(
    model: object, X_test: np.ndarray, y_test: np.ndarray
) -> dict[str, float]:
    predykcje = model.predict(X_test)
    prawdopodobienstwo = prawdopodobienstwo_klasy(model, X_test, klasa=0)
    return oblicz_metryki(y_test, predykcje, prawdopodobienstwo)


def zapisz_wykresy(
    model: object,
    X_test: np.ndarray,
    y_test: np.ndarray,
    nazwy_cech: np.ndarray,
    progi: list[dict[str, float]],
    permutacje: object,
) -> None:
    predykcje = model.predict(X_test)
    prawdopodobienstwo_zlosliwego = prawdopodobienstwo_klasy(
        model, X_test, klasa=0
    )
    macierz = confusion_matrix(y_test, predykcje, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(6, 5))
    obraz = ax.imshow(macierz, cmap="Blues")
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["złośliwy (0)", "łagodny (1)"],
        yticklabels=["złośliwy (0)", "łagodny (1)"],
        xlabel="Przewidziana klasa",
        ylabel="Rzeczywista klasa",
        title="Macierz pomyłek najlepszego modelu bazowego",
    )
    for wiersz in range(2):
        for kolumna in range(2):
            ax.text(kolumna, wiersz, str(macierz[wiersz, kolumna]), ha="center", va="center")
    fig.colorbar(obraz, ax=ax, label="Liczba obserwacji")
    fig.tight_layout()
    fig.savefig(KATALOG_WYKRESOW / "01_macierz_pomylek.png", dpi=150)
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y_test == 0, prawdopodobienstwo_zlosliwego)
    auc = roc_auc_score(y_test == 0, prawdopodobienstwo_zlosliwego)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"Model (AUC = {auc:.3f})", color="#4472C4")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Losowy klasyfikator")
    ax.set(
        xlabel="Odsetek fałszywie dodatnich (FPR)",
        ylabel="Czułość wykrywania nowotworu złośliwego",
        title="Krzywa ROC — klasa złośliwa (0)",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(KATALOG_WYKRESOW / "02_krzywa_roc.png", dpi=150)
    plt.close(fig)

    progi_x = [wiersz["prog"] for wiersz in progi]
    fig, ax = plt.subplots(figsize=(7, 5))
    for kolumna, etykieta in (
        ("precision", "Precision — klasa złośliwa"),
        ("recall", "Recall — klasa złośliwa"),
        ("f1", "F1 — klasa złośliwa"),
    ):
        ax.plot(progi_x, [wiersz[kolumna] for wiersz in progi], marker="o", label=etykieta)
    ax.set(
        xlabel="Próg prawdopodobieństwa klasy złośliwej",
        ylabel="Wartość metryki",
        title="Wpływ progu decyzyjnego",
        ylim=(0, 1.05),
        xticks=progi_x,
    )
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(KATALOG_WYKRESOW / "03_wplyw_progu.png", dpi=150)
    plt.close(fig)

    kolejnosc = np.argsort(permutacje.importances_mean)[-10:]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(
        nazwy_cech[kolejnosc],
        permutacje.importances_mean[kolejnosc],
        xerr=permutacje.importances_std[kolejnosc],
        color="#70AD47",
    )
    ax.set(
        xlabel="Średni spadek F1 klasy złośliwej po przetasowaniu",
        title="10 najważniejszych cech (ważność permutacyjna)",
    )
    fig.tight_layout()
    fig.savefig(KATALOG_WYKRESOW / "04_waznosc_cech.png", dpi=150)
    plt.close(fig)


def main() -> None:
    KATALOG_WYKRESOW.mkdir(exist_ok=True)
    dane = load_breast_cancer()
    X, y = dane.data, dane.target
    X_tr, X_te, y_tr, y_te = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=SEED,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    modele_bazowe = {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=5000, random_state=SEED)),
            ]
        ),
        "DecisionTree": DecisionTreeClassifier(max_depth=4, random_state=SEED),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, random_state=SEED, n_jobs=-1
        ),
    }

    print("KLASYFIKACJA — breast_cancer (scikit-learn)")
    print(f"Próbek: {len(y)}; cech: {X.shape[1]}")
    print(
        f"Podział: trening={len(y_tr)}, test={len(y_te)} "
        f"(stratyfikowany, random_state={SEED})"
    )
    print("Klasy: 0 = nowotwór złośliwy, 1 = nowotwór łagodny.")
    print("Metryki precision/recall/F1 w tabeli porównawczej dotyczą klasy 1.")
    print("Dodatkowo raportowane są metryki klasy złośliwej (0).")

    modele_dopasowane: dict[str, object] = {}
    wyniki: dict[str, dict[str, float]] = {}
    wyniki_cv: dict[str, float] = {}
    for nazwa, model in modele_bazowe.items():
        cv_scores = cross_val_score(
            model, X_tr, y_tr, cv=cv, scoring=SCORER_ZLOSLIWY_F1, n_jobs=1
        )
        wyniki_cv[nazwa] = float(cv_scores.mean())
        model.fit(X_tr, y_tr)
        modele_dopasowane[nazwa] = model
        wyniki[nazwa] = ocen_model(model, X_te, y_te)

    najlepszy_bazowy = max(wyniki_cv, key=wyniki_cv.get)
    print("\n--- 1. Porównanie modeli bazowych (test) ---")
    print(
        f"{'Model':>20} {'Accuracy':>9} {'Prec.1':>8} {'Rec.1':>8} "
        f"{'F1.1':>8} {'AUC':>8} {'Recall 0':>9} {'F1 0':>8}"
    )
    for nazwa, metryki in wyniki.items():
        print(
            f"{nazwa:>20} {metryki['accuracy']:>9.3f} "
            f"{metryki['precision_klasa_1_lagodny']:>8.3f} "
            f"{metryki['recall_klasa_1_lagodny']:>8.3f} "
            f"{metryki['f1_klasa_1_lagodny']:>8.3f} "
            f"{metryki['auc_klasa_0_zlosliwy']:>8.3f} "
            f"{metryki['recall_klasa_0_zlosliwy']:>9.3f} "
            f"{metryki['f1_klasa_0_zlosliwy']:>8.3f}"
        )
    print(
        f"Model do analizy macierzy/progów wybrano wyłącznie na podstawie "
        f"średniego CV F1 dla klasy złośliwej: {najlepszy_bazowy} "
        f"(F1 CV={wyniki_cv[najlepszy_bazowy]:.3f})."
    )

    print("\n--- 2. Macierz pomyłek najlepszego modelu bazowego ---")
    najlepszy_model = modele_dopasowane[najlepszy_bazowy]
    predykcje_najlepszego = najlepszy_model.predict(X_te)
    macierz = confusion_matrix(y_te, predykcje_najlepszego, labels=[0, 1])
    print("Wiersze = klasa rzeczywista [złośliwy (0), łagodny (1)].")
    print("Kolumny = klasa przewidziana [złośliwy (0), łagodny (1)].")
    print(macierz)
    print(
        f"FN nowotworu złośliwego (rzeczywista klasa 0 przewidziana jako 1): "
        f"{macierz[0, 1]}. To groźniejszy błąd diagnostyczny niż FP "
        f"(łagodny przypadek uznany za złośliwy; {macierz[1, 0]}). "
        "Można ograniczyć FN przez obniżenie progu dla klasy 0 albo "
        "zastosowanie class_weight='balanced', sprawdzając równocześnie "
        "wzrost liczby fałszywych alarmów."
    )

    print("\n--- 3. Progi decyzyjne dla wykrywania klasy złośliwej (0) ---")
    p_zlosliwy = prawdopodobienstwo_klasy(najlepszy_model, X_te, klasa=0)
    wyniki_progow: list[dict[str, float]] = []
    for prog in (0.3, 0.5, 0.7):
        pred_prog = np.where(p_zlosliwy >= prog, 0, 1)
        wiersz = {
            "prog": prog,
            "precision": float(
                precision_score(y_te, pred_prog, pos_label=0, zero_division=0)
            ),
            "recall": float(
                recall_score(y_te, pred_prog, pos_label=0, zero_division=0)
            ),
            "f1": float(f1_score(y_te, pred_prog, pos_label=0, zero_division=0)),
        }
        wyniki_progow.append(wiersz)
        print(
            f"próg={prog:.1f}: precision={wiersz['precision']:.3f}, "
            f"recall={wiersz['recall']:.3f}, F1={wiersz['f1']:.3f}"
        )
    najwyzszy_recall = max(w["recall"] for w in wyniki_progow)
    progi_z_najwyzszym_recall = [
        w for w in wyniki_progow if w["recall"] == najwyzszy_recall
    ]
    najlepszy_prog = max(progi_z_najwyzszym_recall, key=lambda w: w["precision"])
    etykiety_progow = ", ".join(format(w["prog"], ".1f") for w in progi_z_najwyzszym_recall)
    print(
        f"Najwyższy recall ({najwyzszy_recall:.3f}) osiągają progi "
        f"{etykiety_progow}. "
        f"Wśród nich próg {najlepszy_prog['prog']:.1f} ma wyższe precision "
        "w tym podziale. Przy innym koszcie FN/FP wybór może być inny; "
        "nie jest to uniwersalny próg kliniczny."
    )

    print("\n--- 4. GridSearchCV dla lasu losowego ---")
    siatka = {
        "n_estimators": [100, 300],
        "max_depth": [None, 4, 8],
    }
    grid = GridSearchCV(
        RandomForestClassifier(random_state=SEED, n_jobs=1),
        siatka,
        cv=cv,
        scoring=SCORER_ZLOSLIWY_F1,
        n_jobs=-1,
        refit=True,
    )
    grid.fit(X_tr, y_tr)
    model_strojony = grid.best_estimator_
    metryki_strojone = ocen_model(model_strojony, X_te, y_te)
    wyniki["RandomForest_tuned"] = metryki_strojone
    wyniki_cv["RandomForest_tuned"] = float(grid.best_score_)
    modele_dopasowane["RandomForest_tuned"] = model_strojony
    metryki_domyslne = wyniki["RandomForest"]
    print(f"Najlepsze parametry: {grid.best_params_}")
    print(
        f"F1 CV klasy złośliwej: {grid.best_score_:.3f}; "
        f"F1 test domyślnego lasu: {metryki_domyslne['f1_klasa_0_zlosliwy']:.3f}; "
        f"F1 test dostrojonego lasu: {metryki_strojone['f1_klasa_0_zlosliwy']:.3f}."
    )
    print("Zbiór testowy nie był używany do doboru parametrów.")

    print("\n--- 5. Wpływ niezbalansowania klas ---")
    model_balanced = RandomForestClassifier(
        n_estimators=300,
        random_state=SEED,
        n_jobs=-1,
        class_weight="balanced",
    )
    model_balanced.fit(X_tr, y_tr)
    metryki_balanced = ocen_model(model_balanced, X_te, y_te)
    wyniki["RandomForest_balanced"] = metryki_balanced
    wyniki_cv["RandomForest_balanced"] = float(
        cross_val_score(
            RandomForestClassifier(
                n_estimators=300,
                random_state=SEED,
                n_jobs=1,
                class_weight="balanced",
            ),
            X_tr,
            y_tr,
            cv=cv,
            scoring=SCORER_ZLOSLIWY_F1,
            n_jobs=1,
        ).mean()
    )
    print(
        f"Las domyślny: recall klasy złośliwej="
        f"{metryki_domyslne['recall_klasa_0_zlosliwy']:.3f}, "
        f"precision={metryki_domyslne['precision_klasa_0_zlosliwy']:.3f}, "
        f"F1={metryki_domyslne['f1_klasa_0_zlosliwy']:.3f}, "
        f"accuracy={metryki_domyslne['accuracy']:.3f}."
    )
    print(
        f"Las class_weight='balanced': recall klasy złośliwej="
        f"{metryki_balanced['recall_klasa_0_zlosliwy']:.3f}, "
        f"precision={metryki_balanced['precision_klasa_0_zlosliwy']:.3f}, "
        f"F1={metryki_balanced['f1_klasa_0_zlosliwy']:.3f}, "
        f"accuracy={metryki_balanced['accuracy']:.3f}."
    )
    print(
        "Ważenie klas zwiększa karę za błędy w klasie rzadszej, ale może "
        "zmienić precision, accuracy i recall w przeciwnych kierunkach. "
        "Kierunek i skala zmian zależą od danych, dlatego należy ocenić "
        "je na walidacji/testach, a nie zakładać poprawę każdej metryki."
    )

    naglowki_metryk = ["model", "f1_malignant_cv", *next(iter(wyniki.values())).keys()]
    zapisz_csv(
        KATALOG_PROJEKTU / "wyniki_modeli.csv",
        naglowki_metryk,
        [
            [nazwa, wyniki_cv[nazwa], *metryki.values()]
            for nazwa, metryki in wyniki.items()
        ],
    )
    zapisz_csv(
        KATALOG_PROJEKTU / "wyniki_progow.csv",
        ["prog_prawdopodobienstwa_klasy_0", "precision_klasy_0", "recall_klasy_0", "f1_klasy_0"],
        [
            [wiersz["prog"], wiersz["precision"], wiersz["recall"], wiersz["f1"]]
            for wiersz in wyniki_progow
        ],
    )
    zapisz_csv(
        KATALOG_PROJEKTU / "macierz_pomylek.csv",
        ["rzeczywista_przewidziana", "zlosliwy_0", "lagodny_1"],
        [
            ["zlosliwy_0", int(macierz[0, 0]), int(macierz[0, 1])],
            ["lagodny_1", int(macierz[1, 0]), int(macierz[1, 1])],
        ],
    )

    print("\n--- Ważność permutacyjna cech ---")
    permutacje = permutation_importance(
        model_strojony,
        X_te,
        y_te,
        n_repeats=10,
        random_state=SEED,
        scoring=SCORER_ZLOSLIWY_F1,
        n_jobs=-1,
    )
    kolejnosc = np.argsort(permutacje.importances_mean)[::-1]
    for indeks in kolejnosc[:10]:
        print(
            f"{dane.feature_names[indeks]:>28}: "
            f"{permutacje.importances_mean[indeks]:.4f}"
        )
    zapisz_csv(
        KATALOG_PROJEKTU / "waznosc_cech.csv",
        ["cecha", "sredni_spadek_f1_klasy_zlosliwej", "odchylenie"],
        [
            [
                dane.feature_names[indeks],
                float(permutacje.importances_mean[indeks]),
                float(permutacje.importances_std[indeks]),
            ]
            for indeks in kolejnosc
        ],
    )

    zapisz_wykresy(
        najlepszy_model,
        X_te,
        y_te,
        dane.feature_names,
        wyniki_progow,
        permutacje,
    )
    print(f"\nWyniki CSV zapisano w: {KATALOG_PROJEKTU}")
    print(f"Wykresy zapisano w: {KATALOG_WYKRESOW}")


if __name__ == "__main__":
    main()
