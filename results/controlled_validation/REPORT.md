# Controlled validation results

Validation split only. Protocol in PROTOCOL.md. Gap = seen − unseen AUROC, in points (×100), with 95% paired passage-group bootstrap intervals (1,000 replicates).

## AUROC by feature set

| Features | Generator | C | Seen | Unseen | Gap (95% CI) | TPR@5%FPR seen | TPR@5%FPR unseen |
|---|---|---:|---:|---:|---|---:|---:|
| word | ChatGPT | 100 | 0.9921 | 0.9830 | 0.9 (0.7–1.1) | 0.961 | 0.918 |
| word | Davinci | 100 | 0.9667 | 0.9186 | 4.8 (4.3–5.3) | 0.827 | 0.673 |
| word | Cohere | 100 | 0.9723 | 0.8865 | 8.6 (7.8–9.4) | 0.854 | 0.546 |
| word | Dolly | 100 | 0.9279 | 0.8667 | 6.1 (5.6–6.8) | 0.665 | 0.533 |
| char | ChatGPT | 10 | 0.9939 | 0.9862 | 0.8 (0.6–0.9) | 0.977 | 0.934 |
| char | Davinci | 10 | 0.9671 | 0.9301 | 3.7 (3.3–4.1) | 0.858 | 0.712 |
| char | Cohere | 10 | 0.9760 | 0.9295 | 4.7 (4.1–5.2) | 0.890 | 0.704 |
| char | Dolly | 30 | 0.9386 | 0.8891 | 5.0 (4.4–5.5) | 0.749 | 0.610 |
| combined | ChatGPT | 30 | 0.9961 | 0.9913 | 0.5 (0.4–0.6) | 0.984 | 0.958 |
| combined | Davinci | 100 | 0.9770 | 0.9361 | 4.1 (3.7–4.6) | 0.882 | 0.735 |
| combined | Cohere | 100 | 0.9839 | 0.9313 | 5.3 (4.6–5.9) | 0.921 | 0.700 |
| combined | Dolly | 100 | 0.9514 | 0.8992 | 5.2 (4.7–5.8) | 0.768 | 0.649 |

## Unseen AUROC by domain (combined features)

| Domain | ChatGPT | Davinci | Cohere | Dolly |
|---|---:|---:|---:|---:|
| arxiv | 0.989 (gap 0.6, n=429+429) | 0.771 (gap 15.4, n=429+429) | 0.806 (gap 16.1, n=429+429) | 0.770 (gap 12.0, n=429+429) |
| reddit | 0.991 (gap 0.6, n=419+419) | 0.982 (gap 1.1, n=419+419) | 0.985 (gap 0.8, n=419+157) | 0.961 (gap 2.5, n=419+419) |
| wikihow | 0.998 (gap 0.1, n=462+462) | 0.986 (gap 0.7, n=462+462) | 0.994 (gap 0.3, n=462+462) | 0.923 (gap 3.6, n=462+462) |
| wikipedia | 0.992 (gap 0.4, n=490+488) | 0.961 (gap 1.8, n=490+490) | 0.919 (gap 5.0, n=490+389) | 0.918 (gap 3.6, n=490+438) |

## Length as a cue

AUROC of passage length alone (no model) for separating validation humans from each generator.

| Generator | Length-only AUROC | Median length human / AI | Share at 2,000-char cap human / AI |
|---|---:|---|---|
| ChatGPT | 0.512 | 1926 / 1704 | 0.21 / 0.27 |
| Davinci | 0.552 | 1926 / 1998 | 0.21 / 0.40 |
| Cohere | 0.360 | 1926 / 1413 | 0.21 / 0.16 |
| Dolly | 0.451 | 1926 / 1560 | 0.21 / 0.28 |
