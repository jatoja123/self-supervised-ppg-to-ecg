## TODO
https://docs.google.com/document/d/1fiiL4DOnCN8WLSbW0wa_914JwptnmbwTQueajf95_vI/edit?tab=t.0

## Co zrobiliśmy:
- niektóre pliki nie miały rozszerzenia .py, poprawiłem
- train.py pokazywał ładowanie danych jako losowe okna PPG/EKG, bez wczytywania ich znikąd
- pobrałem dane who-is-alyx, zrobiłem ich wczytywanie, matchowanie i podział na okna z pokryciem 20%
- chat wykrył błąd: zastąpił rekurencyjną odległość Frecheta wersją iteracyjną - ryzyko wywalenia się kodu
- Chat proponował mi dodanie l1_loss do straty generatora, ale nie jest to uwzględniane w publikacji - można sprawdzić wpływ. Ustawiłem na 0
- zreplikowałem pre-processing na podstawie artykułu, którego nie było - plik data.py pokazywał wczytywanie danych w innym podziale folderów/formacie i po preprocessingu
- dodałem wczytywanie konfiguracji z pliku YAML, przykładową konfigurację lite i przekopiowaną ichniejszą (base)
- możliwość zmniejszenia danych - data_fraction - wybierz tylko jakiś % uczestników
- dodałem zapisywanie metryk do W&B - przy uczeniu dyskryminatora oraz generatora
- dodatkowo zapisywanie konfiguracji startowej przy eksperymencie (kiedyś się na to naciąłem)
- dodałem zapisywanie najlepszego modelu po treningu
- dodałem stałe wydzielanie konkretnej liczby osób do walidacji i testu, niezależnie od data_fraction
- poprawiłem upsamplowanie PPG z liniowego na cubic spline
- możliwość uruchomienia wielu eksperymentów
- dopisanie nowych metryk ewaluacyjnych  
- nowy potok danych możliwy do zaadoptowania do różnych zbiorów
- dodany zbiór BIDMC (adapter `bidmc`): wspólny zegar EKG/PPG, ale stałe opóźnienie PPG ~0.66 s (dłuższe niż RR!) - korygowane korelacją wzajemną; opis w zbiory_danych.md
- dodany zbiór WESAD (adapter `wesad`): opóźnienie PPG dryfuje do ~30 ms/min, więc jest śledzone lokalnie, a potem każde uderzenie wyrównane osobno jak w Alyx; tylko okna PPG z wyraźnym tętnem (~50% nagrania); opis w zbiory_danych.md
- dodany zbiór CapnoBase (adapter `capnobase`): jeden monitor, opóźnienie fizjologiczne 0.25–0.55 s; to samo wyrównanie co WESAD (wspólny beat_alignment.py); lokalnie 13 z 42 przypadków w CSV

### Nowy potok danych
- Dane z zbioru np. Dane Alyx -> adapter synchronizuje, przenosi na wspólną częstotliwość, wycina dziury -> cache: cachowanie wg ustawień
- Zbiory mają role SSL, train (tylko GAN), split (podział train/val/test!) - ustawianie w config
- Potem z cache -> preprocessing: ładowane są chunki, resampling, filtrowanie szumów, dzielone na okna, wycięcie płaskich okien, normalizacja okna do [-1, 1]
- -> Podział na zbiory val/train/test wg osób
- -> DataLoader składa w paczki i ładuje dataset do modelu


## Loss i metryki
- W pierwszym etapie SSL jest cross entropy loss bo model przyporządkowuje transformację sygnału do typu transformacji 0/1.
Dla mnie ryzykowna jest ta 'intuicja' w pre-trenowaniu modelu. Można sprawdzić czy to naprawdę pomaga, dla mniejszego modelu/danych.
- Walidacja to 10-fold cross-validation
- W drugim kroku generator ma Wasserstein loss czyli po prostu ocena dyskryminatora. Potencjalny problem: słaba odwzorowywalność spowrotem na PPG
- W drugim kroku dyskryminator ma Wassersterin loss czyli
D(fake) - D(real) + Gradient penalty (ograniczna nadmierne zmiany, wpsiera stabilność)
Czyli jeśli Dyskryminator ocenia Fake jako prawdziwy lub real jako fałszywy to duży loss.
- Podczas treningu oprócz start walidowano 10% danych
- Metryki testów: RMSE; Pearson; Frechet Distance; MAE HR - wyznaczanie tętna z fake/real sygnału EKG
Intuicja:
RMSE - dokładność rekonstrukcji
Pearson - zgodność skali, amplitudy
Fretchet D - podobny kształt krzywych
MAE HR - poprawność fizjologiczna

## Triki i Techniki
- Resampling: sprowadzanie próbek z różnych danych do wspólnej częstotliwości 
### W generatorze UNet+Transformer
* Batch Normalization	dla CNN encodera, bottlenecka i decodera
* Layer Normalization	dla Transformera
* Learned positional embedding dla Transformera - czyli embeddujemy same pozycje w sekwencji
* Dropout (0.1) w Attention i MLP Transformera
* Skip connections w U-Net - łączy dane stare i nowe
* Residual connections - sumuje wejście i wyjście (liczy się poprawka wejścia)
* Funkcja aktywacji GELU dla CNN i Transformera
* Funkcja aktywacji Tanh dla wyjścia Generatora
* Early stopping patience=12, z użyciem L1_loss na walidacji (ale nie ma tego w Loss_fn)
* Czyli bezwzględna różnica między sygnałami. Jeśli nasz sygnał zbyt się rozjedzie (w dowolnej osi) - zatrzymujemy uczenie.
* NIE ma żadnego gradient penalty np l1/l2
* Strata Wasserstein - TYLKO ocena dyskryminatora
### W dyskryminatorze - CNN + Transformer
* Dyskryminator — CNN + Transformer
* Layer Normalization	w CNN i Transformerze (nie używa BatchNorm)
* Dropout (0.1) w Attention i MLP Transformera
* Residual connections w Transformerze
* Gradient Penalty dla WGAN-GP
* Self Supervised Learning - nauka cech EKG
* Transfer learning + freezing (zamrożenie warstw) - Po etapie SSL
* Strata wasserstain - różnica między oceną real a fake. Ciekawe, że sama wartość nie ma znaczenia, tylko różnica między dwoma.
## Serie eksperymentów
* Pojedynczy run z nadpisaniem: `python code/train.py --config lite.yaml --set data_fraction=0.25 --set num_unet_layers=3`
* Seria z pliku: `python code/run_experiments.py configs/experiments/data_fraction.yaml` (najpierw `--dry-run`)
  * `grid` = iloczyn kartezjański wartości, `fixed` = wspólne nadpisania, `group` = grupa w W&B
  * Wszystkie configi są sprawdzane przed startem; podsumowanie w `results/series_<grupa>_<czas>.json`
* `num_unet_layers`: każdy poziom U-Net dzieli długość przez 2, więc okno musi dzielić się przez 2^N.
  Przy 8 s i 130 Hz (1040 = 16 * 65) dozwolone N = 1..4. Kanały: base * 2^(i-1), max base * 8.
