# Confusion matrices (combined features, threshold 0.5)

Rows: actual label. Columns: predicted label. Human = 0, AI = 1. Validation split.

## ChatGPT, seen (n = 3,598)

| Actual / predicted | Human 0 | AI 1 |
|---|---:|---:|
| Human 0 | 1,688 | 112 |
| AI 1 | 21 | 1,777 |

Precision 0.941, recall 0.988, F1 0.964.

## ChatGPT, unseen (n = 3,598)

| Actual / predicted | Human 0 | AI 1 |
|---|---:|---:|
| Human 0 | 1,671 | 129 |
| AI 1 | 51 | 1,747 |

Precision 0.931, recall 0.972, F1 0.951.

## Davinci, seen (n = 3,600)

| Actual / predicted | Human 0 | AI 1 |
|---|---:|---:|
| Human 0 | 1,689 | 111 |
| AI 1 | 179 | 1,621 |

Precision 0.936, recall 0.901, F1 0.918.

## Davinci, unseen (n = 3,600)

| Actual / predicted | Human 0 | AI 1 |
|---|---:|---:|
| Human 0 | 1,714 | 86 |
| AI 1 | 500 | 1,300 |

Precision 0.938, recall 0.722, F1 0.816.

## Cohere, seen (n = 3,237)

| Actual / predicted | Human 0 | AI 1 |
|---|---:|---:|
| Human 0 | 1,689 | 111 |
| AI 1 | 103 | 1,334 |

Precision 0.923, recall 0.928, F1 0.926.

## Cohere, unseen (n = 3,237)

| Actual / predicted | Human 0 | AI 1 |
|---|---:|---:|
| Human 0 | 1,699 | 101 |
| AI 1 | 394 | 1,043 |

Precision 0.912, recall 0.726, F1 0.808.

## Dolly, seen (n = 3,548)

| Actual / predicted | Human 0 | AI 1 |
|---|---:|---:|
| Human 0 | 1,689 | 111 |
| AI 1 | 347 | 1,401 |

Precision 0.927, recall 0.801, F1 0.860.

## Dolly, unseen (n = 3,548)

| Actual / predicted | Human 0 | AI 1 |
|---|---:|---:|
| Human 0 | 1,738 | 62 |
| AI 1 | 718 | 1,030 |

Precision 0.943, recall 0.589, F1 0.725.
