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
