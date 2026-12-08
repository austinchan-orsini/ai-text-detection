# Baseline presentation outline

Use two slides for about two minutes. If only one slide is available, use the condensed version below.

This outline borrows the sequence of evaluation design, method, results, and limitations from [Team 1's reference presentation](references/Team%201%20ML%20Final.pptx), especially slides 4, 5, and 15. Their task and balanced-accuracy results are different from ours, so do not compare their scores with our AUROC.

## Slide 1: Does detection transfer to an unseen generator?

### Put on the slide

- **Model:** Word + character TF-IDF → logistic regression → human or AI score.
- **Seen:** Train on human passages and all four AI generators.
- **Unseen:** Leave one generator out of training.
- **Evaluation:** Compare both models on identical validation human passages and passages from the target generator.
- **Split by passage group:** Keep each human passage and its generated versions together.

Small footer: “TF-IDF + logistic regression baseline · Validation only · Test performance not evaluated.”

### Suggested visual

Use two parallel training paths feeding into the same evaluation box:

```text
Human + all four generators ─────→ Seen model ────┐
                                                ├→ Same validation passages → Compare AUROC
Human + three generators ────────→ Unseen model ──┘
```

### What to say

“Our question is whether an AI-text detector still works when the text comes from a generator it did not train on. We use a simple baseline: TF-IDF captures word and character patterns, and logistic regression predicts human or AI. We compare a model trained on all four generators with one that excludes the target generator. Both are evaluated on exactly the same validation passages. We also split by passage group, so a human passage and its generated versions stay together. That prevents paired versions from crossing the training and evaluation splits.”

“This gives us a baseline for measuring how detection changes when the generator is excluded from training. There is one tuning limitation I’ll explain with the results.”

## Slide 2: Baseline AUROC drops for every held-out generator

### Put on the slide

| Target generator | Seen AUROC | Unseen AUROC | Drop in AUROC points |
|---|---:|---:|---:|
| ChatGPT | 0.9961 | 0.9911 | 0.0050 |
| Davinci | 0.9768 | 0.9396 | 0.0372 |
| Cohere | 0.9837 | 0.9317 | 0.0521 |
| Dolly | 0.9555 | 0.9043 | 0.0512 |

- Largest observed gaps: Cohere and Dolly, about 0.05 AUROC points.
- At threshold 0.5, missed Dolly AI passages increase from 346 to 741 out of 1,748.
- **Next:** Clean punctuation-spacing artifacts, use source-only tuning with larger `C` candidates, and estimate uncertainty.

Visible footer: “Preliminary validation results. Target generator influenced hyperparameter selection; punctuation artifacts remain. Confidence intervals pending.”

### Suggested visual

Use a grouped bar chart with seen and unseen AUROC for each generator, or the compact table above. Label any shortened AUROC axis clearly. Keep all eight confusion matrices in backup material rather than crowding this slide.

### What to say

“Our baseline shows an AUROC drop for every generator when that generator is excluded from training. The drop is small for ChatGPT, about 0.005, and larger for Cohere and Dolly, about 0.05. These are observed validation differences; we have not yet estimated their uncertainty.”

“These are preliminary results because we chose the regularization parameter using validation data from all generators. So the held-out generator was absent from training, but it still influenced tuning. We also identified punctuation-spacing artifacts that may make detection easier. Our next experiment will address both issues, check values above C equals 10, and add uncertainty estimates. If we compare with DistilBERT, both models will use the same cleaned data.”

### Explaining the error example

Say: “For Dolly, the unseen model missed about 42% of AI passages, compared with about 20% for the seen model. The human false-positive counts also changed, so this is a fixed-threshold illustration, not a comparison at a matched false-positive rate.”

The corresponding human false-positive counts are 106 and 65 out of 1,800. Do not describe these confusion matrices as operating at 5% FPR. The separate TPR-at-5%-FPR metric comes from the evaluation ROC curve.

## If you only have one slide

**Title:** “TF-IDF baseline shows weaker detection of held-out generators”

Put a single setup sentence above the Slide 2 table:

“Word + character TF-IDF and logistic regression; passage-group splits; seen and unseen models evaluated on identical validation rows.”

Below the table, use one takeaway and one caveat:

- “Observed AUROC drops range from 0.0050 to 0.0521.”
- “Preliminary: source-only tuning, artifact cleanup, and uncertainty estimates are next.”

Retain the visible footer explaining that the target generator influenced tuning and test performance has not been evaluated.

### What to say in about one minute

“We built a TF-IDF and logistic-regression baseline to study transfer to unseen generators. We keep passage groups together when splitting the data, and compare seen and unseen models on the same validation passages. AUROC drops for every held-out generator, with the largest observed drops for Cohere and Dolly at about 0.05. These findings are preliminary: tuning used all validation generators, and punctuation-spacing artifacts remain. Next we will clean those artifacts, tune without the target generator, test larger C values, and quantify uncertainty. We have not evaluated test performance.”

## Sources and backup material

- [Baseline results](results/baseline_reproduction/baseline_results.csv): all numerical AUROC claims above.
- [Baseline evaluation report](results/baseline_reproduction/REPORT.md): eight labeled confusion matrices and run verification details.
- [Progress notes](PROGRESS.md): method walkthrough, TA feedback, limitations, and next steps.

Present these figures as the **TF-IDF + logistic regression baseline**, with preliminary validation results. Artifact cleanup and the final controlled experiment remain pending. Do not claim that cleanup, a larger `C`, or DistilBERT improves performance before those experiments are run.
