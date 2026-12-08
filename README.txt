NAUKA O DANYCH I — ZADANIE 4

Autor: Maciej Grochowski
Numer albumu: 66190

TEMAT

Plik klasyfikacja.py wykonuje klasyfikacje binarna na zbiorze breast_cancer
dostarczanym przez scikit-learn. Porownuje regresje logistyczna, drzewo
decyzyjne i las losowy, analizuje macierz pomylek i progi, dobiera
parametry lasu, sprawdza class_weight="balanced" oraz waznosc cech.

WAŻNA INTERPRETACJA ETYKIET

W tym zbiorze klasa 0 oznacza nowotwor zlosliwy, a klasa 1 nowotwor
lagodny. Domyslne precision, recall i F1 w scikit-learn dotycza klasy 1,
dlatego skrypt oznacza je jawnie jako metryki klasy lagodnej i dodatkowo
raportuje metryki klasy zlosliwej. Progi wykrywania choroby stosowane sa
do prawdopodobienstwa klasy 0. FN oznacza pominięty nowotwor zlosliwy.

ZAKRES ANALIZY

1. Porownanie modeli na tym samym podziale: accuracy, precision, recall,
   F1, AUC oraz recall i F1 dla nowotworu zlosliwego.
2. Macierz pomylek, wskazanie grozniejszego bledu FN i sposobow jego
   ograniczania.
3. Precision, recall i F1 dla progow 0.3, 0.5 i 0.7 dla klasy zlosliwej.
4. GridSearchCV lasu losowego dla n_estimators i max_depth.
5. Porownanie domyslnego lasu z class_weight="balanced".
6. Waznosc permutacyjna cech dla F1 klasy zlosliwej.

Podzial danych jest stratyfikowany, test_size=0.2, random_state=42.
Skalowanie regresji logistycznej jest w Pipeline, aby uniknac przecieku
informacji w walidacji krzyzowej. Model do analizy macierzy i progow
wybierany jest na podstawie pieciokrotnego CV F1 klasy zlosliwej, nie
wyniku testowego. Test sluzy do koncowej oceny.

STRUKTURA PROJEKTU

Zad_4/
|-- klasyfikacja.py
|-- requirements.txt
|-- README.md
|-- README.txt
|-- wyniki_modeli.csv (generowany)
|-- wyniki_progow.csv (generowany)
|-- macierz_pomylek.csv (generowany)
|-- waznosc_cech.csv (generowany)
`-- wykresy/ (generowane)

WYMAGANIA I URUCHOMIENIE

Python 3.10 lub nowszy. Instalacja pakietow:
python -m pip install -r .\requirements.txt

W katalogu Zad_4 uruchom:
python .\klasyfikacja.py

Zbior jest wbudowany w scikit-learn i nie wymaga pobierania. Program
wypisuje metryki i interpretacje oraz zapisuje tabele CSV i wykresy.

PLIKI WYNIKOWE

wyniki_modeli.csv — metryki modeli i F1 z walidacji krzyzowej.
wyniki_progow.csv — metryki klasy zlosliwej dla progow 0.3, 0.5 i 0.7.
macierz_pomylek.csv — liczebnosci bledow dla etykiet 0 i 1.
waznosc_cech.csv — sredni spadek F1 po przetasowaniu cechy.
wykresy/ — macierz pomylek, krzywa ROC, progi i waznosc cech.

INTERPRETACJA

Pominiecie nowotworu zlosliwego (FN dla klasy 0) jest zwykle grozniejsze
niz falszywy alarm. Nizszy prog klasy 0 lub class_weight="balanced" moze
zwiekszyc recall, ale czesto obniza precision. Accuracy nie powinna byc
jedyna miara. Wyniki maja charakter edukacyjny i nie sluza do diagnozy.

REPOZYTORIUM

https://github.com/MacieyUBB/Nauka-o-danych-zad-4
