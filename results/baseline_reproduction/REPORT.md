# Original baseline reproduction

Validation only. Original all-generator tuning and punctuation-spacing artifacts are retained.
This is not the cleaned, controlled experiment. See environment.json for versions, hashes, and the training command.

## AUROC comparison

| Generator | Original seen | Reproduced seen | Original unseen | Reproduced unseen | Reproduced gap |
|---|---:|---:|---:|---:|---:|
| chatgpt | 0.996080 | 0.996088 | 0.991107 | 0.991103 | 0.004985 |
| davinci | 0.976802 | 0.976756 | 0.939522 | 0.939558 | 0.037198 |
| cohere | 0.983796 | 0.983744 | 0.931487 | 0.931652 | 0.052091 |
| dolly | 0.955505 | 0.955470 | 0.904255 | 0.904294 | 0.051177 |

## Confusion matrices

Threshold: score >= 0.5 predicts AI. Labels: human = 0, AI = 1.
Rows are actual labels; columns are predicted labels. Each paired setting uses identical validation rows.

### chatgpt: seen

Evaluation passages: 3598.

| Actual / predicted | Human 0 | AI 1 |
|---|---:|---:|
| Human 0 | 1694 | 106 |
| AI 1 | 23 | 1775 |

### chatgpt: unseen

Evaluation passages: 3598.

| Actual / predicted | Human 0 | AI 1 |
|---|---:|---:|
| Human 0 | 1670 | 130 |
| AI 1 | 56 | 1742 |

### davinci: seen

Evaluation passages: 3600.

| Actual / predicted | Human 0 | AI 1 |
|---|---:|---:|
| Human 0 | 1694 | 106 |
| AI 1 | 174 | 1626 |

### davinci: unseen

Evaluation passages: 3600.

| Actual / predicted | Human 0 | AI 1 |
|---|---:|---:|
| Human 0 | 1716 | 84 |
| AI 1 | 491 | 1309 |

### cohere: seen

Evaluation passages: 3237.

| Actual / predicted | Human 0 | AI 1 |
|---|---:|---:|
| Human 0 | 1694 | 106 |
| AI 1 | 95 | 1342 |

### cohere: unseen

Evaluation passages: 3237.

| Actual / predicted | Human 0 | AI 1 |
|---|---:|---:|
| Human 0 | 1696 | 104 |
| AI 1 | 404 | 1033 |

### dolly: seen

Evaluation passages: 3548.

| Actual / predicted | Human 0 | AI 1 |
|---|---:|---:|
| Human 0 | 1694 | 106 |
| AI 1 | 346 | 1402 |

### dolly: unseen

Evaluation passages: 3548.

| Actual / predicted | Human 0 | AI 1 |
|---|---:|---:|
| Human 0 | 1735 | 65 |
| AI 1 | 741 | 1007 |

## Reproduction checks

The runner verified that saved predictions reproduce its aggregate metrics, seen and unseen evaluation row identities match, and reference file hashes are unchanged.
Numeric table differences are in comparison.json. JSON values and any changed feature names or example text are compared in extras_comparison.json.
The original environment was not recorded, so numerical differences cannot be attributed to a specific package change from these outputs alone.
