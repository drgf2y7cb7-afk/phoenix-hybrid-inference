# Benchmark notes

Gemma used unchanged **Gemma 4 26B-A4B-it UD-IQ4_XS** weights, 65,536-token INT8 KV capacity, a 4 GiB host prefix cache, one request at a time, and no speculation. Historical hardware was RTX 4060 + RTX 2070; the exact CPU SKU for those runs was not verified.

| Gemma, one recorded pass per setting | Control decode | Loan + history decode | Control total | Loan + history total |
|---|---:|---:|---:|---:|
| Short | 66.64 tok/s | 65.60 tok/s | 2.042 s | 2.081 s |
| 12K prompt | 49.64 tok/s | 50.12 tok/s | 5.563 s | 5.549 s |
| Cached 12K follow-up | 63.13 tok/s | 65.45 tok/s | 0.615 s | 0.625 s |
| 63K prompt | 42.69 tok/s | 44.35 tok/s | 31.064 s | 31.034 s |
| Structured response | 54.01 tok/s | 50.35 tok/s | 0.847 s | 0.883 s |

Control is the expansion build without the opt-in features, not stock NInfer. The 63K first-text times were 30.335 and 30.332 seconds. With bounded prewarm, 63K decode dropped to 40.63 tok/s and total time edged up to 31.088 seconds. Automatic cache sizes varied with free VRAM; these are not estimates of repeat-run variation. The preceding adaptive experiment reduced one 63K whole request from 36.830 to 30.949 seconds vs the earlier always-hybrid path, but decode dropped from 49.22 to 43.23 tok/s. The expansion gate passed 40 exact full-vocabulary comparisons with actual borrowed-cache hits; the separate prewarm gate passed 40. An earlier adaptive coding fixture passed 7/7, not a fresh expansion coding run.

| Flint Q8: RTX 4060 + GTX 1080 Ti, Ryzen 7 3700X | 4060 only | 4060 + 1080 Ti |
|---|---:|---:|
| Short decode | 28.11 tok/s | 27.55 tok/s |
| 5,200-token raw prompt decode | 23.60 tok/s | 22.62 tok/s |
| 5,216-token chat prompt decode | 24.56 tok/s | 25.56 tok/s |

Flint first-token time improved **5.59 → 2.39 seconds within the hybrid** after a scheduling change; the final 4060-only short reference was 2.385 s. The final gate passed 48 exact native/hybrid comparisons plus 96 exact replay comparisons, including phase transitions. Stage memory, race and synchronization checks passed; they do not cover the whole runtime. The coding fixture passed 7/7 on the packed 3:1 build before the final scheduling-only change and was not rerun afterward. These single-run screens show functionality and mixed speed, not a universal gain. The Flint and Gemma result sets are not a matched GPU comparison.

