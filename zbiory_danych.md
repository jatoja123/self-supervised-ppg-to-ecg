# Charakterystyka zbiorów danych

## BIDMC PPG and Respiration

**Źródło:** PhysioNet, `bidmc-ppg-and-respiration-dataset-1.0.0` (Pimentel i in., IEEE TBME 2016).
Fragmenty wycięte z MIMIC II matched waveform database: monitory przyłóżkowe szpitala
Beth Israel Deaconess (Boston).
**Lokalnie:** `data/BIDMC/` (rozpakowany zip; adapter sam znajduje katalog `bidmc_csv`).
**Adapter:** [code/data/sources/bidmc.py](code/data/sources/bidmc.py), testy:
[tests/test_bidmc_source.py](tests/test_bidmc_source.py).
**Konfiguracja:** `datasets: {alyx: {use: [split, ssl]}, bidmc: {use: [ssl, train]}}`
(tak jak w publikacji BIDMC tylko dokłada danych do SSL i treningu GAN).

### Zawartość

| | |
| --- | --- |
| Nagrania | 53 × 8 min (60 001 próbek), łącznie ~7 h |
| Pacjenci | **46** (MIMIC II ID); `s03386` i `s11342` mają po 4 nagrania, `s25323` 2 |
| Populacja | pacjenci OIOM: micu 46, ccu 6, sicu 1; 32 K / 20 M, wiek do 90+ |
| Sygnały | 125 Hz: PLETH (PPG), EKG (zawsze odprowadzenie **II**, zwykle też V, AVR, czasem I, III, MCL), RESP, czasem ABP/CVP/ART |
| Parametry | HR, PULSE, RESP, SpO2 co 1 s; ręczne oznaczenia oddechów (2 anotatorów) |
| Formaty | WFDB (`.dat/.hea`), Matlab (`bidmc_data.mat`), CSV (`bidmc_csv/`), adapter czyta CSV |
| Skala | bez jednostek fizycznych, wartości ok. 0–1 (część PPG do ~4) |

### Synchronizacja: w większości zsynchronizowane

EKG i PPG pochodzą z jednego monitora i mają **wspólny zegar próbkowania**. W żadnym
nagraniu nie ma przerw ani wartości NaN, a przesunięcie między sygnałami nie dryfuje
w czasie. To duża różnica względem Who is Alyx?, gdzie dwa urządzenia (Polar H10 +
Empatica) mają osobne zegary i trzeba dopasowywać każde uderzenie osobno.

### Duże, stałe opóźnienie PPG względem EKG

Szczyt skurczowy PPG przychodzi **0.54–0.80 s** po załamku R (mediana **0.66 s**,
10–90 percentyl 0.60–0.70 s). To dużo więcej niż sam czas przejścia fali tętna
(ok. 0.2–0.4 s do palca). Resztę najpewniej dokłada przetwarzanie w monitorze.
W obrębie jednego nagrania opóźnienie jest stałe.

Opóźnienie jest często **dłuższe od odstępu RR** (najkrótszy RR ≈ 0.48 s). Dlatego
naiwne „najbliższe R przed szczytem PPG” w ~1/4 nagrań daje pozornie 0.05–0.12 s,
bo szczyt zostaje dopasowany do następnego uderzenia. Tak samo zawiodłoby
dopasowanie z adaptera Alyx (dopuszcza opóźnienia -0.05…0.5 s).

**Jak to obsłużono:** dla każdego nagrania opóźnienie jest liczone korelacją wzajemną
ciągu impulsów R z przefiltrowanym PPG, tylko w zakresie 0.45–0.90 s. Ten zakres jest
węższy niż najkrótszy RR, więc następne uderzenie nie może zostać wybrane. Potem cały
PPG jest przesuwany wstecz o to opóźnienie, żeby szczyty skurczowe wypadały na
załamkach R, tak jak w danych Alyx po wyrównaniu. Po przesunięciu mediana odległości
szczyt PPG – najbliższe R wynosi 8 ms (1 próbka), a 98.6% uderzeń mieści się w 0.1 s.

### Jakość sygnału

- **Obcięty czubek R:** w ~15 nagraniach EKG dochodzi do granicy zakresu (często
  -0.5 / 1.5) na 1–3 próbki w każdym uderzeniu. To lekkie zniekształcenie QRS, więc
  takie nagrania zostają.
- **Nasycenie i zaniki:** odcinki dłuższe niż 0.1 s na min/maks sygnału albo dowolnie
  płaskie odcinki dłuższe niż 0.5 s (w EKG lub PPG) są wycinane razem z marginesem 1 s.
  Krótkie „schodki” kwantyzacji przy słabym sygnale (0.1–0.25 s, w środku zakresu)
  nie są usuwane.
- **bidmc_32 (s17756) jest pominięte:** 19% próbek EKG leży na granicach zakresu.
- **Najwięcej wycięte:** bidmc_14 (408 s z 480), bidmc_52 (427 s), bidmc_40 (433 s).

### Po przetworzeniu (130 Hz, okna 8 s, nakładanie 20%)

- 52 nagrania, **409 min** z 424 możliwych,
- **3 694 okna, 45 pacjentów** (43–296 okien na pacjenta; najwięcej mają osoby z kilkoma nagraniami).
  Jest 45, a nie 46, bo jedyny pacjent nagrania 32 wypada.
- ID w treningu: `bidmc/<MIMIC ID>`, np. `bidmc/s03386`. Kilka nagrań tej samej osoby
  nigdy nie trafi do różnych części podziału.

### Uwagi do eksperymentów

- Domena jest inna niż w Alyx: chorzy pacjenci na OIOM, starsi, monitor przyłóżkowy
  zamiast opaski i pasa piersiowego. Może pojawiać się arytmia, a EKG jest w
  odprowadzeniu II, a nie z pasa piersiowego.
- Wyrównanie usuwa czas przejścia fali tętna (PTT), więc model nie uczy się opóźnienia.
  To ta sama konwencja co w Alyx.
- BIDMC i MIMIC PERform (`data/mimic_perform_*`) pochodzą z rodziny MIMIC (II vs III).
  Przy łączeniu tych zbiorów warto sprawdzić, czy nie powtarzają się pacjenci.

## WESAD (Wearable Stress and Affect Detection)

**Źródło:** Schmidt i in., ICMI 2018; Uniwersytet w Siegen. Badanie laboratoryjne stresu
i emocji: każda osoba nosi jednocześnie pas piersiowy **RespiBAN** (z EKG) i opaskę
**Empatica E4** (z PPG) na nadgarstku.
**Lokalnie:** `data/WESAD/` zawiera 2 osoby, **S11** (K, 26 lat) i **S13** (M, 28 lat),
oraz `wesad_readme.pdf`.
**Adapter:** [code/data/sources/wesad.py](code/data/sources/wesad.py) (wyrównanie we wspólnym
[code/data/sources/beat_alignment.py](code/data/sources/beat_alignment.py)), testy:
[tests/test_wesad_source.py](tests/test_wesad_source.py).
**Konfiguracja:** `wesad: {use: [ssl, train]}`. Tak jak w publikacji, WESAD dokłada
danych do SSL i treningu GAN.

### Pliki jednej osoby (`SX/`)

| Plik | Zawartość |
| --- | --- |
| `SX.pkl` (~0.85 GB) | **główny plik:** `signal/chest/{ECG, EDA, EMG, Resp, Temp, ACC}` po 700 Hz, `signal/wrist/{BVP 64 Hz, ACC 32 Hz, EDA 4 Hz, TEMP 4 Hz}`, `label` (700 Hz), `subject` |
| `SX_respiban.txt` (~230 MB) | surowe dane z pasa (OpenSignals): 8 kanałów 16-bit w jednostkach ADC, nagłówek JSON z czasem startu (czas lokalny) |
| `SX_E4_Data.zip` | pełny eksport z opaski (dłuższy niż w `pkl`), z `IBI.csv`/`HR.csv` wyliczonymi z PPG |
| `SX_quest.csv` | kolejność i czasy faz (w minutach) oraz kwestionariusze (PANAS, STAI, SAM, SSSQ) |
| `SX_readme.txt` | wiek, płeć, wzrost, waga; kawa, sport i palenie w dniu badania |

`SX.pkl` to pickle z Pythona 2 (`encoding="latin1"`). **Zwykłe `pickle.load` uruchamia
kod zapisany w pliku**, dlatego adapter powinien używać `Unpickler`, który przepuszcza
tylko klasy tablic numpy. Tak było czytane do tej analizy. EKG jest w mV, wartości ok.
-1…1.5, lekko obcięte na 1.5 (0.0001% próbek). Załamki R są dodatnie we wszystkich
uderzeniach.

**Etykiety** (`label`): 0 = przejścia i nieokreślone (~35–40 min), 1 = baseline
(~20 min), 2 = stress, TSST (~11 min), 3 = amusement (~6 min), 4 = meditation (2 ×
~6.5 min), 5–7 = do pominięcia (krótkie czytanie kwestionariuszy). Kolejność faz
różni się między osobami: S11 ma stres przed rozrywką, S13 odwrotnie.

### Długość i wyrównanie w `pkl`

- S11: **87 min** (5 233 s), S13: **92 min** (5 537 s). Pas i opaska mają w `pkl` równą długość.
- Fragment z opaski w `pkl` to **dosłowna kopia** danych E4, bez przepróbkowania,
  przycięta od 1 188 s (S11) i 1 263 s (S13) nagrania opaski. Autorzy wyrównali dwa
  urządzenia **jednym przesunięciem** w czasie: według publikacji na podstawie gestu
  podwójnego stuknięcia widocznego w akcelerometrach.

### Synchronizacja: dwa zegary i opóźnienie, które dryfuje

Jest gorzej niż w BIDMC. Opóźnienie szczytu PPG względem załamka R **nie jest stałe**.
Przesuwa się płynnie w czasie, o kilkanaście do kilkudziesięciu ms na minutę, i to
raz w jedną, raz w drugą stronę:

| Odcinek (czyste, spokojne fragmenty) | Opóźnienie | Zmiana |
| --- | --- | --- |
| S13, 77–88 min | 0.64 → 0.27 s | **-31 ms/min** |
| S13, 17–27 min | 1.12 → 1.38 s | ok. +25 ms/min |
| S11, 78–84 min | 0.98 → 1.10 s | **+19 ms/min** |
| S11, 2–8 min | 0.88 → 1.00 s | ok. +20 ms/min |

Pierwszy i trzeci wiersz zmierzyłem na pojedynczych uderzeniach: 50–77 uderzeń na
minutę, rozrzut w obrębie minuty ok. ±30 ms. Pozostałe pochodzą z korelacji wzajemnej
w odcinkach 60 s. W ciągu sesji opóźnienie wędruje w zakresie ponad 1 s, czyli więcej
niż jeden odstęp RR. Jego bezwzględna wartość jest niejednoznaczna z dokładnością do
RR (0.45–0.87 s), a fizjologiczny czas przejścia fali tętna do nadgarstka to ok.
0.2–0.4 s. Zmienny kierunek wyklucza zwykły stały dryf zegara. Przyczyny nie znam:
możliwe są gubione albo powtarzane próbki w którymś urządzeniu. Dane z opaski w `pkl`
nie są przepróbkowane, więc to nie jest efekt obróbki autorów.

**Jak to obsłużono w adapterze:**
1. Opóźnienie jest śledzone korelacją wzajemną ciągu załamków R z PPG w odcinkach 60 s
   z krokiem 15 s, w zakresie 0–1.6 s. Śledzenie startuje od najczystszego odcinka
   (korelacja ≥ 0.35) i idzie w obie strony, za każdym razem wybierając kandydata
   najbliższego bieżącemu opóźnieniu (maks. 80 ms na krok). Dzięki temu nie przeskakuje
   na sąsiednie uderzenie. Po 2 min bez użytecznego odcinka startuje od nowa z
   następnego czystego.
2. Każdy szczyt PPG jest łączony z załamkiem R zgodnym ze śledzonym opóźnieniem
   (tolerancja ±80 ms).
3. Zegar PPG jest wyginany **przez każdą dopasowaną parę** (szczyt PPG → załamek R),
   tak samo jak w adapterze Alyx. Każdy szczyt skurczowy ląduje na swoim R, a zmienność
   czasu przejścia fali z uderzenia na uderzenie jest usuwana. Wcześniej próbowałem
   płynnej krzywej (mediana z 15 uderzeń): przy tej samej liczbie okien dawała luźniejsze
   wyrównanie i inną konwencję niż Alyx. Dane rwała nie sama metoda „każde uderzenie
   osobno”, tylko jeszcze wcześniejsza reguła wycinania (odstępy i gęstość dopasowań).
   Obecny filtr jakości z punktu 4 tego problemu nie ma.
4. Zostaje tylko PPG z **wyraźnym tętnem** (autokorelacja > 0.5 w blokach 8 s, krok
   2 s), położone najwyżej 2 s od dopasowanego uderzenia. To jednocześnie usuwa
   artefakty ruchowe i fragmenty, w których opóźnienie jest nieznane.
5. EKG 700 Hz → 130 Hz przez `resample_poly` (z filtrem antyaliasingowym), PPG 64 Hz →
   130 Hz cubic spline na przesuniętym zegarze.

**Wynik wyrównania** (szczyt PPG – najbliższy R w gotowych oknach po filtrach z
`data/preprocess.py`):

| | mediana ze znakiem | 10–90 percentyl | w ±50 ms | w ±100 ms |
| --- | --- | --- | --- | --- |
| S11 | 0 ms | -85…+46 ms | 77% | 82% |
| S13 | -38 ms | -46…0 ms | 86% | 90% |

Płynna krzywa dawała -92…+100 ms (S11) i -77…+23 ms (S13). Stałe przesunięcie
ok. -35 ms w S13 występuje w obu wariantach, prawdopodobnie przez różnicę w wykrywaniu
szczytów (64 Hz w adapterze, 130 Hz po filtrach). Nie badałem tego. To wciąż mniej
precyzyjnie niż w BIDMC (8 ms), bo słabsze PPG daje mniej dokładne szczyty.

### Jakość sygnałów (okna 8 s, krok 6.4 s)

| | S11 | S13 |
| --- | --- | --- |
| Okna | 817 | 864 |
| EKG regularne (RR 0.3–1.6 s, CV < 0.2) | **99%** | **99%** |
| PPG z wyraźnym tętnem (autokorelacja > 0.5) | 37% | 34% |

PPG według fazy:

| Faza | S11 | S13 |
| --- | --- | --- |
| baseline | 59% | 38% |
| **stress (TSST)** | **2%** | **2%** |
| amusement | 60% | 37% |
| meditation | 44% | 64% |
| przejścia (label 0) | 30% | 29% |

- **EKG z pasa jest bardzo dobre** w każdej fazie.
- **Słabym ogniwem jest PPG z nadgarstka.** W czasie TSST (mówienie, gestykulacja)
  PPG praktycznie nie nadaje się do użytku. Jakość mocno spada z ruchem ręki: w S13
  korelacja pokrycia uderzeń wykrytych przez E4 z ruchem to -0.47.
- Dla porównania ta sama miara na PPG Empatica z Alyx (12 sesji, VR) daje **9%** okien
  z wyraźnym tętnem, więc WESAD jest i tak ok. 4 razy czystszy.
- PPG: bez NaN, bez płaskich odcinków > 0.5 s, surowe jednostki E4 (1–99 percentyl
  ok. ±300, przy ruchu skoki do ±1 400).

### Po przetworzeniu (130 Hz, okna 8 s, nakładanie 20%)

- S11: 45.0 z 87.2 min → **305 okien**; S13: 43.4 z 92.3 min → **298 okien**.
  Razem **603 okna, 2 osoby**.
- Wyraźne tętno ma **87–89% okien** wyjściowych. Przed filtrem było to 34–37%.
- ID w treningu: `wesad/S11`, `wesad/S13`.
- Pełny zbiór (15 osób: S2–S17 bez S1 i S12) dałby szacunkowo ok. 4 500 okien.

### Uwagi do eksperymentów

- Domena jest bliska Alyx (to samo PPG Empatica na nadgarstku, młodzi zdrowi ludzie),
  ale bez ruchu z gry VR. Faza stresu zmienia tętno: RR spada do ~0.45–0.5 s.
- Filtr jakości PPG jest w adapterze. Fazę stresu i tak prawie w całości usuwa, bo
  tylko ok. 2% jej okien ma wyraźne tętno.
- `SX.pkl` jest czytany ograniczonym unpicklerem: przepuszcza tylko klasy tablic numpy,
  a plik z jakimkolwiek innym obiektem odrzuca.
- Do sprawdzenia po pobraniu reszty osób: jak wygląda u nich dryf i ile zostaje okien.
  Parametry śledzenia (krok 80 ms na 15 s, próg 0.35) dobrałem tylko na S11 i S13.

## CapnoBase (IEEE TBME Respiratory Rate Benchmark)

**Źródło:** Karlen i in., IEEE TBME 2013; zbiór CapnoBase. Nagrania z planowych zabiegów
w znieczuleniu: EKG, PPG (pulsoksymetr) i CO₂ z jednego monitora, po 8 min.
**Lokalnie:** `data/CapnoBase/` to **niepełne pobranie**. `MANIFEST.TXT` wymienia 42
przypadki, a pliki są rozrzucone: `*_signal.csv` mają **13 przypadków** (0009, 0028,
0029, 0030, 0035, 0038, 0105, 0115, 0122, 0148, 0311, 0312, 0331). Kolejnych 8 (0016,
0032, 0103, 0147, 0149, 0150, 0330, 0370) jest tylko w `.mat`, czyli w MATLAB v7.3
(HDF5), którego bez biblioteki `h5py` nie da się wczytać.
**Adapter:** [code/data/sources/capnobase.py](code/data/sources/capnobase.py) czyta CSV,
a wyrównanie robi [code/data/sources/beat_alignment.py](code/data/sources/beat_alignment.py).
Testy: [tests/test_capnobase_source.py](tests/test_capnobase_source.py).
**Konfiguracja:** `capnobase: {use: [ssl, train]}` (jak w publikacji).

### Zawartość

| | |
| --- | --- |
| Przypadki | 42 × 8 min; według publikacji 29 dzieci i 13 dorosłych, jeden przypadek na osobę |
| Numeracja | 03xx to dorośli (13 przypadków, wiek 32–59 lat w lokalnych `meta.csv`), 00xx/01xx to dzieci (2–16 lat). Wynika to z liczby przypadków i metadanych, numeracja nie jest nigdzie opisana |
| Wentylacja | spontaniczna albo kontrolowana (`param.csv`, `meta.csv`) |
| Sygnały | `signal.csv`: `co2_y`, `pleth_y`, `ecg_y`, wszystkie **300 Hz**, bez kolumny czasu |
| Etykiety | `labels.csv`: ręczne szczyty EKG i PPG oraz artefakty od ekspertów (tylko część przypadków) |
| Inne | `reference.csv` (HR, RR), `SFresults.csv` (wyniki algorytmu Smart Fusion), `meta.csv` (wiek, waga) |
| Skala | EKG ok. ±6…±46 (jednostki monitora), PPG od ±2 do granic zakresu -10.16…+10.24 (osiąga je 8 z 13 przypadków); wartości zaokrąglone do 0.01 |

### Synchronizacja: wspólny zegar, opóźnienie fizjologiczne

EKG i PPG pochodzą **z jednego monitora**, jak w BIDMC: wspólny zegar, bez dryfu i bez
NaN. Opóźnienie szczytu PPG po załamku R jest **fizjologiczne** i wynosi
**0.25–0.55 s** w zależności od przypadku. To czas przejścia fali tętna do palca, bez
dodatkowego opóźnienia monitora jak w BIDMC. W obrębie 8 min prawie się nie zmienia:
zwykle o ≤ 30 ms, a w 0115 rośnie powoli z 0.42 do 0.51 s.

Pomiar zgadza się z ekspertami: w 5 przypadkach z ręcznymi etykietami mediana „szczyt
PPG – poprzedzający R” różni się od mediany z korelacji wzajemnej o ≤ 15 ms (np. 0035: 0.270 s
wobec 0.27–0.28, 0312: 0.350 wobec 0.36–0.37).

Uwaga na dzieci: odstęp RR sięga ok. 0.5 s, więc opóźnienie 0.5 s to już prawie cały
odstęp między uderzeniami. Stałe okno opóźnień jak w BIDMC (0.45–0.90 s) by tu nie
zadziałało.

**Jak to obsłużono:** tym samym kodem co WESAD
([beat_alignment.py](code/data/sources/beat_alignment.py)): śledzenie opóźnienia, potem
**każde uderzenie wyrównane osobno**, jak w Alyx, plus filtr jakości PPG. Śledzenie
złapało opóźnienie we wszystkich 29 odcinkach każdego przypadku.

### Jakość sygnału

- **PPG jest czyste:** korelacja z ciągiem załamków R 0.5–0.7. Wyraźne tętno ma
  97–100% okien wyjściowych.
- **Zaniki z monitora:** płaskie odcinki 2 s (0115, w obu sygnałach), 1.9 s (0030,
  PPG) i 5.1 s (0312, PPG) są wycinane z marginesem 1 s.
- **Obcięte PPG w każdym uderzeniu:** 0009 ma ścięte doliny (3.9% próbek na minimum),
  0029 doliny i część szczytów. Ścięcia trwają 0.1–0.36 s. Pierwotnie wycinała je
  reguła nasycenia i traciło się 30–40% tych nagrań. Teraz dla PPG wycinane są tylko
  zaniki (> 0.5 s), a krótkie ścięcia zostają, tak jak ścięte czubki R w BIDMC. Reguła
  nasycenia (> 0.1 s na granicy zakresu) nadal działa dla EKG. Na wynik WESAD ta zmiana
  nie wpływa (sprawdzone: identyczne okna).
- EKG: bez obcięć i zaników poza 0115.

### Po przetworzeniu (130 Hz, okna 8 s, nakładanie 20%)

- 13 przypadków, **941 okien** (62–74 na przypadek). Najwięcej wycięto w 0115 (438 s
  z 480) i 0312 (455 s).
- Wyrównanie (szczyt PPG – najbliższy R w gotowych oknach): mediana 0 ms, 10–90
  percentyl -31…+23 ms, **99%** w ±50 ms. To najlepiej ze wszystkich zbiorów z
  wyrównaniem każdego uderzenia osobno.
- EKG 300 → 130 Hz przez `resample_poly` (z filtrem antyaliasingowym). PPG przed
  splajnem przechodzi przez filtr dolnoprzepustowy (0.45 × 130 Hz), bo jest zmniejszane
  z 300 Hz.
- ID w treningu: `capnobase/0009` itd.

### Uwagi do eksperymentów

- Domena: pacjenci w znieczuleniu, nieruchomi, w większości **dzieci**: wysokie tętno,
  inna morfologia EKG (np. dominacja prawej komory u małych dzieci). PPG jest z palca,
  nie z nadgarstka.
- Żeby mieć wszystkie 42 przypadki, wystarczy pobrać brakujące `*_signal.csv` (i
  `*_param.csv`). Obsługa `.mat` wymagałaby nowej zależności `h5py`.

## Porównanie synchronizacji: artykuł, WESAD w literaturze, Who is Alyx?

**Artykuł (Yalcin i Latoschik, Front. Physiol. 2026, sekcja 5.3):** jedno zdanie:
dane EKG i PPG „zsynchronizowano”, tak że szczyt skurczowy PPG jest dokładnie
wyrównany z załamkiem R. Nie podają metody, zakresu opóźnień ani tego, czy
wyrównanie było stałe, czy osobne dla każdego uderzenia. Nie piszą nic o dryfie ani o
odrzucaniu słabego PPG. Dla Alyx piszą tylko, że strumienie wszystkich czujników
uruchomiono jednocześnie w ich oprogramowaniu do pomiarów (sekcja 3.3).

**WESAD według autorów zbioru (`wesad_readme.pdf`, II i II.3):** pas i opaska trzeba
zsynchronizować ręcznie. Osoba stuka dwa razy dłonią z opaską w klatkę piersiową, a
wzór w akcelerometrach obu urządzeń wyznacza przesunięcie. `SX.pkl` to wynik tej
ręcznej synchronizacji: **jedno przesunięcie na osobę**, bez korekty dryfu.

**WESAD w innych pracach:** Watanabe i in. (UbiComp Companion 2025, arXiv 2510.06158)
szukają przesunięcia PPG–EKG w zakresie ±2 s co 20 ms i biorą to, które daje najwięcej
dopasowanych uderzeń (tolerancja 150 ms, za Charltonem i in., którzy szukali ±10 s).
Dryfu nie modelują: „na oko dryfowało znacznie mniej”. Nie znalazłem pracy, która
mierzyłaby dryf w WESAD. Ogólne metody z literatury to korelacja wzajemna oraz
dopasowanie przesunięcia i liniowego dryfu do ciągów czasów uderzeń.

**Who is Alyx?:** brak jakiejkolwiek procedury synchronizacji w artykule i w README
zbioru (żadnego stuknięcia, wspólnego zegara, NTP ani LSL). W plikach są indeksy
próbek i czas odbioru paczek Bluetooth na komputerze. Adapter odtwarza czas z
indeksu i nominalnej częstotliwości. Zmierzone tą samą metodą co w WESAD (surowe
zegary, 11 sesji, śledzenie udało się w 5): opóźnienie **dryfuje o 60–100 ms/min,
zawsze w tę samą stronę**, czyli ok. 0.1–0.17% różnicy tempa zegarów. To 3–4 razy
szybciej niż w WESAD i w ciągu 45 min przesuwa się o kilka sekund. Dlatego adapter Alyx
wyrównuje każde uderzenie osobno.

| | BIDMC | CapnoBase | WESAD | Who is Alyx? |
| --- | --- | --- | --- | --- |
| Urządzenia | jeden monitor | jeden monitor | pas RespiBAN + opaska E4 | pas Polar H10 + opaska E4 |
| Zegar | wspólny | wspólny | osobne; ręczne przesunięcie na start (stuknięcie) | osobne; brak procedury, start „jednocześnie” |
| Opóźnienie PPG po R | stałe 0.54–0.80 s | fizjologiczne 0.25–0.55 s, prawie stałe | dryf ok. 20–30 ms/min, zmienia kierunek | dryf ok. 60–100 ms/min, jeden kierunek |
| Wyrównanie w adapterze | jedno przesunięcie na nagranie | jak WESAD (wspólny `beat_alignment`) | śledzenie co 15 s, potem każde uderzenie osobno (jak Alyx) + filtr jakości | każde uderzenie osobno (-0.05…0.5 s) |
