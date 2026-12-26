# Controlled experiments (validation set)

## 7.1 Linear vs cosine (matched short runs, same evaluation masks)

| Schedule | Masked | t | Loss | Top-1 % | Top-5 % |
|---|---:|---:|---:|---:|---:|
| linear | 25% | 25 | 4.545 | 16.86 | 35.32 |
| linear | 50% | 50 | 5.027 | 12.45 | 28.28 |
| linear | 75% | 75 | 5.573 | 7.98 | 20.59 |
| linear | 100% | 100 | 6.308 | 2.90 | 11.32 |
| cosine | 25% | 33 | 4.913 | 13.42 | 30.16 |
| cosine | 50% | 50 | 5.287 | 10.07 | 24.37 |
| cosine | 75% | 67 | 5.714 | 6.74 | 18.79 |
| cosine | 100% | 100 | 6.301 | 2.90 | 11.32 |

## 7.2 Number of reverse steps (confidence-based)

| Steps | Token acc % | BLEU | ROUGE-L | Distinct-1 | Distinct-2 | MiniGPT loss | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | 2.02 | 0.57 | 11.61 | 60.0 | 93.8 | 4.25 | 0.76 |
| 8 | 2.01 | 0.63 | 11.28 | 52.7 | 88.2 | 3.48 | 1.21 |
| 16 | 1.95 | 0.63 | 11.05 | 49.8 | 82.3 | 3.12 | 2.52 |
| 32 | 1.92 | 0.76 | 11.08 | 50.1 | 78.3 | 2.80 | 6.46 |

## 7.3 Corruption level (one forward pass)

| Masked | Loss | Top-1 % | Top-5 % |
|---:|---:|---:|---:|
| 25% | 3.889 | 26.16 | 47.56 |
| 50% | 4.544 | 18.96 | 37.31 |
| 75% | 5.330 | 10.57 | 24.73 |
| 100% | 6.294 | 2.93 | 11.29 |

## 7.4 Decoding strategy (16 steps)

| Strategy | Token acc % | BLEU | ROUGE-L | Distinct-1 | Distinct-2 | MiniGPT loss | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| random | 1.52 | 0.52 | 11.19 | 79.5 | 98.3 | 4.10 | 8.37 |
| confidence | 1.95 | 0.63 | 11.05 | 49.8 | 82.3 | 3.12 | 8.17 |
| remask | 1.90 | 0.58 | 11.36 | 51.0 | 83.1 | 3.06 | 8.21 |

Real validation text: Distinct-1 85.4, Distinct-2 97.9, MiniGPT loss 4.84
