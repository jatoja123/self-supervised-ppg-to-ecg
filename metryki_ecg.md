# Metryki do ewaluacji generowania EKG z PPG

Konwencje w przykładach: `y` – prawdziwe EKG, `g` – wygenerowane EKG (1D `numpy`, ta sama długość), `fs` – częstotliwość próbkowania [Hz].

Wspólny kod pomocniczy (importy i detekcja R-peaków):

```python
import numpy as np
from scipy.spatial.distance import cdist
from scipy.signal import find_peaks, welch
from scipy.stats import entropy

def peaks(x, fs):
    return find_peaks(x, distance=int(0.3 * fs), height=np.percentile(x, 90))[0]
```

| Nazwa funkcji | Intuicja – dlaczego pasuje | Jak się ją liczy | Przykładowy kod (Python) |
|---|---|---|---|
| **Odległość Frécheta (FD)** *(z pracy)* | Ocenia podobieństwo kształtu i kolejności próbek, więc wykrywa zniekształcenia przebiegu, których średni błąd nie pokazuje. | Dla każdego dopasowania punktów obu krzywych bierze największą odległość euklidesową między sparowanymi punktami, a z wszystkich dopasowań wybiera to o najmniejszej wartości: FD = min_Q max_i d(y_i, g_i). | `def frechet(y, g):`<br>`  n = len(y); t = np.arange(n)`<br>`  d = cdist(np.c_[t, y], np.c_[t, g])`<br>`  c = np.full((n, n), np.inf); c[0, 0] = d[0, 0]`<br>`  for i in range(n):`<br>`    for j in range(n):`<br>`      if i or j:`<br>`        c[i,j] = max(d[i,j], min(c[i-1,j] if i else np.inf, c[i,j-1] if j else np.inf, c[i-1,j-1] if i and j else np.inf))`<br>`  return c[-1, -1]` |
| **RMSE (mV)** *(z pracy)* | Ma wymiar fizyczny (mV), a kwadrat mocno karze duże błędy, np. źle odtworzony załamek R. | RMSE = √( (1/N) · Σ (y_i − g_i)² ) | `rmse = np.sqrt(np.mean((y - g) ** 2))` |
| **Korelacja Pearsona (ρ)** *(z pracy)* | Mierzy zgodność kształtu niezależnie od przesunięcia i skali amplitudy; wartość bliska 1 oznacza bardzo podobny przebieg. | ρ = (y − ȳ)ᵀ(g − ḡ) / (‖y − ȳ‖₂ · ‖g − ḡ‖₂) | `rho = np.corrcoef(y, g)[0, 1]` |
| **MAE tętna (MAE_HR, BPM)** *(z pracy)* | Sprawdza użyteczność kliniczną: czy tętno z wygenerowanego EKG jest dokładniejsze niż to z wejściowego PPG. | Tętno z każdego segmentu (z odstępów między R-peakami) porównuje się z tętnem prawdziwego EKG: MAE_HR = (1/N) · Σ \|HR_GT,i − HR_gen,i\|. | `def hr(x, fs):`<br>`  p = peaks(x, fs)`<br>`  return 60 / np.mean(np.diff(p) / fs)`<br>`mae_hr = np.nanmean([abs(hr(r, fs) - hr(q, fs)) for r, q in zip(Y, G)])` *(Y, G – listy segmentów)* |
| **R-peak F1 i błąd czasowy** *(propozycja)* | Sprawdza, czy zespoły QRS leżą we właściwych momentach, co RMSE i ρ słabo wychwytują. | Trafieniem jest para R-peaków w oknie ±50 ms; z liczby trafień liczy się precision, recall i F1 = 2PR/(P+R). | `a, b = peaks(y, fs), peaks(g, fs)`<br>`tp = sum(np.min(np.abs(b - p)) <= 0.05 * fs for p in a)`<br>`pr, rc = tp / len(b), tp / len(a)`<br>`f1 = 2 * pr * rc / (pr + rc)` |
| **DTW** *(propozycja)* | Oddziela błąd kształtu od błędu timingu; PPG ma zmienne opóźnienie względem EKG, więc małe dryfy fazy nie zawyżają wyniku. | Suma kosztów na optymalnej ścieżce dopasowania po nieliniowym wyrównaniu osi czasu (programowanie dynamiczne). | `def dtw(y, g):`<br>`  n, m = len(y), len(g)`<br>`  D = np.full((n+1, m+1), np.inf); D[0, 0] = 0`<br>`  for i in range(1, n+1):`<br>`    for j in range(1, m+1):`<br>`      D[i,j] = abs(y[i-1]-g[j-1]) + min(D[i-1,j], D[i,j-1], D[i-1,j-1])`<br>`  return D[n, m]` *(dla długich okien: `fastdtw`)* |
| **Błąd RMSSD (HRV)** *(propozycja)* | Zmienność rytmu beat-to-beat jest ważna np. dla stresu i migotania przedsionków, a MAE_HR bada tylko średnie tętno. | Z R-peaków wyznacza się odstępy RR; RMSSD = √( średnia z (RR_{i+1} − RR_i)² ); metryką jest \|RMSSD_gen − RMSSD_real\|. | `def rmssd(x, fs):`<br>`  rr = np.diff(peaks(x, fs)) / fs * 1000`<br>`  return np.sqrt(np.mean(np.diff(rr) ** 2))`<br>`err = abs(rmssd(y, fs) - rmssd(g, fs))` |
| **Odległość widmowa (LSD / błąd PSD)** *(propozycja)* | GAN-y często wygładzają wysokie częstotliwości lub dodają artefakty, których błędy w dziedzinie czasu nie pokazują. | PSD metodą Welcha dla obu sygnałów, następnie średni kwadrat różnicy logarytmów PSD w wybranym paśmie (np. 0,5–40 Hz), z pierwiastkiem. | `f, a = welch(y, fs, nperseg=256)`<br>`_, b = welch(g, fs, nperseg=256)`<br>`m = (f >= 0.5) & (f <= 40)`<br>`lsd = np.sqrt(np.mean((np.log10(a[m]+1e-12) - np.log10(b[m]+1e-12))**2))` |
| **Dywergencja KL** *(dodatkowa)* | Porównuje rozkłady całych zbiorów, a nie pary sygnałów, więc wykrywa zapadanie się generatora w wąski zestaw kształtów (mode collapse). | D_KL(P‖Q) = Σ P(x) · log(P(x)/Q(x)) na histogramach (wspólne przedziały) amplitud lub cech; wygładzanie ε, by uniknąć nieskończoności. | `r = (min(y.min(), g.min()), max(y.max(), g.max()))`<br>`p, _ = np.histogram(y, 50, r)`<br>`q, _ = np.histogram(g, 50, r)`<br>`kl = entropy(p/p.sum() + 1e-10, q/q.sum() + 1e-10)` |

## Uwagi

- Kod sprawdzono na sygnale syntetycznym (przebiegi impulsowe z szumem); wszystkie funkcje działają, ale na realnych danych próg detekcji R-peaków (`height`) trzeba dopasować do normalizacji sygnału.
- FD i DTW mają złożoność O(N²), więc dla okien 64–160 s (tysiące próbek) warto zdecymować sygnał lub użyć `fastdtw`.
- Metryki z pracy: Yalcin i Latoschik, *Frontiers in Physiology* (2026), sekcja 6.
