# Nauka o danych I — Zadanie 4

Autor: **Maciej Grochowski**  
Numer albumu: **66190**

## Temat

Projekt realizuje klasyfikację binarną na wbudowanym zbiorze
`breast_cancer` z biblioteki scikit-learn. Skrypt
[klasyfikacja.py](./klasyfikacja.py) porównuje regresję logistyczną,
drzewo decyzyjne i las losowy, analizuje błędy diagnostyczne, zmienia próg
decyzyjny, stroi las losowy przez `GridSearchCV`, sprawdza ważenie klas
i oblicza ważność permutacyjną.

## Ważna interpretacja etykiet

Zbiór scikit-learn koduje **0 jako nowotwór złośliwy**, a **1 jako
nowotwór łagodny**. Domyślne metryki precision, recall i F1 scikit-learn
traktują klasę 1 jako dodatnią, dlatego skrypt raportuje je jawnie jako
metryki klasy łagodnej, a obok pokazuje metryki klasy złośliwej. Próg
wykrywania choroby jest stosowany do prawdopodobieństwa klasy 0. To
pozwala właściwie interpretować FN jako pominięty nowotwór złośliwy.

## Zakres analizy

1. Porównanie trzech modeli na wspólnym, stratyfikowanym podziale
   trening/test. Raport obejmuje accuracy, precision, recall, F1 i AUC,
   a także recall i F1 dla klasy złośliwej.
2. Odczyt macierzy pomyłek oraz omówienie kosztu FN i sposobów jego
   ograniczania.
3. Porównanie precision, recall i F1 dla progów 0,3, 0,5 i 0,7 dla
   prawdopodobieństwa nowotworu złośliwego.
4. Dobór `n_estimators` i `max_depth` lasu losowego przez
   `GridSearchCV`, z walidacją krzyżową na danych treningowych.
5. Porównanie lasu domyślnego z `class_weight="balanced"`.
6. Obliczenie i wykres ważności permutacyjnej cech dla F1 klasy złośliwej.

Próg 0,3 oznacza przypisanie klasy złośliwej przy prawdopodobieństwie
nowotworu złośliwego co najmniej 0,3. Niższy próg zwykle zwiększa recall
tej klasy, ale może obniżyć precision i zwiększyć liczbę fałszywych
alarmów. Próg nie jest uniwersalną rekomendacją kliniczną.

Regresja logistyczna szacuje prawdopodobieństwo funkcją logistyczną:

`sigma(z) = 1 / (1 + exp(-z))`, gdzie `z = beta_0 + beta_1*x_1 + ... + beta_p*x_p`.

Współczynniki modelu są wyznaczane przez minimalizację log-loss.
Drzewo wybiera podziały zmniejszające niejednorodność klas (np. indeks
Giniego: `G = 1 - p_0^2 - p_1^2`). Las uśrednia predykcje wielu drzew.

## Walidacja i dobór modelu

Dane są dzielone raz przez `train_test_split` z `stratify=y`,
`test_size=0.2` i `random_state=42`. Standaryzacja jest częścią pipeline’u
regresji logistycznej, więc w walidacji krzyżowej jest dopasowywana
wyłącznie na odpowiednim foldzie treningowym. Modele bazowe są porównywane
na tym samym podziale. Model do macierzy pomyłek i analizy progów wybierany
jest według średniego pięciokrotnego CV F1 dla klasy złośliwej, a nie
wyniku testowego. Test służy do końcowego raportu.

## Struktura projektu

```text
Zad_4/
├── klasyfikacja.py
├── requirements.txt
├── README.md
├── README.txt
├── wyniki_modeli.csv             # generowany przy uruchomieniu
├── wyniki_progow.csv             # generowany przy uruchomieniu
├── macierz_pomylek.csv           # generowany przy uruchomieniu
├── waznosc_cech.csv              # generowany przy uruchomieniu
└── wykresy/                      # generowane przy uruchomieniu
    ├── 01_macierz_pomylek.png
    ├── 02_krzywa_roc.png
    ├── 03_wplyw_progu.png
    └── 04_waznosc_cech.png
```

## Wymagania i uruchomienie

Wymagany jest Python 3.10 lub nowszy. Zbiór jest dostarczany przez
scikit-learn, więc nie trzeba go pobierać z internetu.

W katalogu `Zad_4` wykonaj:

```powershell
python -m pip install -r .\requirements.txt
python .\klasyfikacja.py
```

Program wypisuje porównanie metryk, macierz pomyłek, wyniki progów,
parametry najlepszego lasu i analizę ważności cech. Zapisuje również
tabele CSV oraz wykresy.

## Pliki wynikowe

- `wyniki_modeli.csv` — metryki testowe i F1 z walidacji krzyżowej modeli,
- `wyniki_progow.csv` — precision, recall i F1 klasy złośliwej dla trzech
  progów,
- `macierz_pomylek.csv` — liczebności TN/FP/FN/TP przy etykietach 0 i 1,
- `waznosc_cech.csv` — średni spadek F1 po permutacji każdej cechy,
- `wykresy/` — macierz pomyłek, ROC, wpływ progu i ważność cech.

## Interpretacja

W diagnostyce pominięcie nowotworu złośliwego (FN dla klasy 0) jest
zwykle poważniejsze niż fałszywy alarm (FP). Obniżenie progu klasy 0 lub
zwiększenie jej wagi może podnieść recall, lecz często obniża precision.
Accuracy nie powinna być oceniana samodzielnie. Wyniki dotyczą jednego
podziału i ćwiczeniowego zbioru; nie są narzędziem diagnostycznym.

## Repozytorium

Pełny projekt jest dostępny w repozytorium GitHub:

[MacieyUBB/Nauka-o-danych-zad-4](https://github.com/MacieyUBB/Nauka-o-danych-zad-4)