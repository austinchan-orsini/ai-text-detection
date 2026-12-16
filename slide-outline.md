# Can AI-text detectors recognize text from models they haven't seen?

Working presentation outline, December 9, 2026. Eight slides, including the title slide. Target speaking time: 7 minutes 30 seconds, with 30 seconds for transitions and handoffs. This is an outline for discussion, not a finished script.

## Framing and terminology

Research question: How does excluding an AI model's text from training affect detection performance on text produced by that model?

Use "AI model" or "text source" in the talk. Use "detector" for our TF-IDF classifier to distinguish it from the models that produced the text. "Seen" means the detector trained on outputs from the target model. "Unseen" means we excluded that model's outputs from both training and hyperparameter selection.

The task is binary human/AI classification. We are not predicting which AI model wrote a passage. The experiment compares inclusion versus exclusion at a fixed training budget, which also changes the mix of the remaining AI sources.

## Timing at a glance

| Slide | Topic | Time |
| --- | --- | --- |
| 1 | Research question and motivation | 0:30 |
| 2 | Dataset and seen/unseen comparison | 1:00 |
| 3 | Detector and experimental controls | 1:10 |
| 4 | Main test results | 1:15 |
| 5 | Word and character feature comparison | 0:55 |
| 6 | Domain failures and an example | 1:00 |
| 7 | Detection at a validation-calibrated threshold | 0:55 |
| 8 | Conclusions and limitations | 0:45 |
| Total | Speaking time, before transitions | 7:30 |

## Slide 1: Can AI-text detectors recognize text from models they haven't seen?

**Purpose:** Introduce the question and why it matters.

**On the slide:**

- The chosen title, team names, and course.
- A short subtitle: "Testing how training data affects human/AI classification."

**Suggested visual:** A simple academic title treatment. Keep the research question dominant; settle any artwork when designing the deck.

**Talking points:**

- A detector may encounter text from an AI model absent from its training data.
- We compare the same detection task with and without examples from that model in training.
- Preview the answer: detection remains strong for some sources, but excluding a source consistently reduces performance in our experiments.

**Transition:** "Here's how we make that comparison."

## Slide 2: How we test an unseen AI model

**Purpose:** Make the comparison understandable before introducing results.

**On the slide:**

- M4 subset: 57,213 passages, human text and outputs from ChatGPT, Davinci, Cohere, and Dolly.
- Four domains: arXiv, Reddit, wikiHow, and Wikipedia.
- Seen detector: human text plus outputs from all four AI sources.
- Unseen detector: the same training humans plus outputs from three AI sources, excluding the target.
- Evaluate both detectors on identical human passages and outputs from the target model. Repeat for each target.

**Suggested visual:** Two parallel training paths feeding into the same evaluation population. Highlight one excluded source as the running example.

**Talking points:**

- Clarify that ChatGPT, Davinci, Cohere, and Dolly are the dataset's source labels, not a claim about current products.
- Keep paired human passages and their AI versions together when splitting data.
- Use validation for development and the frozen test evaluation for final performance claims.

**Evidence:** [Protocol](PROTOCOL.md), [dataset inspection](PROJECT_ROADMAP.md).

**Transition:** "We use a simple detector so we can study this change in training data directly."

## Slide 3: Our detector and experimental controls

**Purpose:** Explain the method and why the comparison is credible.

**On the slide:**

- TF-IDF represents word and character patterns; logistic regression produces an AI score.
- Normalize punctuation spacing identically for human and AI passages.
- Match training sizes: 8,388 human passages and 8,388 AI passages per detector.
- Choose regularization using validation text from the included AI sources only.
- Compare word-only, character-only, and combined features.

**Suggested visual:** A small method diagram with a short list of controls beside it.

**Talking points:**

- Word features capture words and short phrases. Character features capture short sequences within word boundaries.
- Formatting differences can provide shortcuts. Cleanup addresses a known punctuation-spacing artifact, but does not establish that all shortcuts are gone.
- Equal budgets keep the comparison from simply giving one detector more training examples.
- The excluded source never contributes to tuning. Both detectors in a pair use the same selected regularization value.
- Mention the expanded C grid only if needed; reserve exact values for backup.

**Evidence:** [Protocol](PROTOCOL.md), [cleanup audit](results/controlled_validation/cleanup_audit.json).

**Transition:** "With these rules fixed, what happens on the test set?"

## Slide 4: Detection drops for every excluded AI source

**Purpose:** Answer the central research question with the main test results.

**On the slide:** Combined-feature test AUROC, with paired uncertainty for the gaps.

| AI source | Seen AUROC | Unseen AUROC | Drop in AUROC points, multiplied by 100 |
| --- | ---: | ---: | ---: |
| ChatGPT | 0.9953 | 0.9894 | 0.59 |
| Davinci | 0.9751 | 0.9330 | 4.21 |
| Cohere | 0.9841 | 0.9279 | 5.63 |
| Dolly | 0.9429 | 0.8955 | 4.74 |

**Suggested visual:** Paired dots or grouped bars for seen/unseen AUROC. Add a compact gap annotation or a separate gap interval panel if readable. Use one consistent convention for AUROC units.

**Talking points:**

- AUROC measures how well AI passages rank above human passages across thresholds. It is not classification accuracy.
- Every source loses performance when excluded from training.
- ChatGPT has the smallest observed gap; Cohere has the largest in the combined representation.
- The 95% intervals use 1,000 paired passage-group bootstrap replicates. They describe evaluation-sample uncertainty conditional on the fitted detectors.

**Evidence:** [Test results](results/controlled_test/test_results.csv). Existing comparison figure: [validation versus test](results/controlled_test/figures/val_vs_test.png). Extract the test portion or create a focused chart when building the slides.

**Transition:** "Does the kind of text feature change how well detection transfers?"

## Slide 5: Which text features transfer best?

**Purpose:** Explain what the feature ablation adds beyond the main comparison.

**On the slide:**

- Compare unseen test AUROC for word-only, character-only, and combined features across all four sources.
- Combined features have the highest observed unseen test AUROC for each source.
- Character-only features outperform word-only features for each source in these test results.

**Suggested visual:** Three series of dots grouped by AI source. Keep the same source order as slide 4.

**Talking points:**

- Character patterns provide useful information beyond word patterns in this dataset.
- Combining both representations gives the best observed unseen performance, but still leaves transfer gaps.
- Avoid claiming statistical significance for differences between feature configurations without a corresponding paired analysis.
- A small seen/unseen gap alone does not mean a detector is better; absolute performance also matters.

**Evidence:** [Test results, all feature configurations](results/controlled_test/test_results.csv). The existing validation ablation figure is [here](results/controlled_validation/figure_auroc.png); label it validation if used instead of a new test chart.

**Transition:** "The overall scores also hide differences between types of text."

## Slide 6: Where does detection struggle?

**Purpose:** Show that performance varies by domain and make a failure concrete.

**On the slide:**

- Combined-feature unseen test AUROC by domain and AI source.
- arXiv is the weakest domain for Davinci, Cohere, and Dolly in the combined-feature test results.
- One short validation false positive or false negative, with its true label and detector prediction clearly marked.

**Suggested visual:** A domain heatmap as the main exhibit, with a short error excerpt beside it. If crowded, move the excerpt to backup and explain the domain finding alone.

**Talking points:**

- A strong aggregate score does not imply equally strong performance on scientific writing, discussion posts, instructions, and encyclopedia text.
- Describe what we observe in the example without claiming to know why the detector made its decision.
- Domain subgroup counts differ. Include counts in labels or notes and retain uncertainty in backup.
- The domain chart uses test results; the error excerpt comes from validation. Label both explicitly.

**Evidence:** [Test domain results](results/controlled_test/test_per_domain.csv), [existing domain figure](results/controlled_test/figures/test_domain.png), [validation error examples](results/controlled_validation/error_examples.md).

**Transition:** "Ranking performance is useful, but a deployed detector must choose when to flag a passage."

## Slide 7: How much AI text do we catch at a fixed threshold?

**Purpose:** Translate ranking performance into detection rates and human false alarms.

**On the slide:** Combined-feature test catch rates at thresholds chosen using validation humans to target at most 5% false positives.

| AI source | Seen AI catch rate | Unseen AI catch rate | Unseen human false-positive rate |
| --- | ---: | ---: | ---: |
| ChatGPT | 98.0% | 95.1% | 5.7% |
| Davinci | 87.0% | 72.6% | 6.6% |
| Cohere | 92.1% | 68.2% | 5.6% |
| Dolly | 75.4% | 63.6% | 6.5% |

**Suggested visual:** Paired catch-rate bars with a small annotation showing observed test false-positive rates. Existing figure: [test catch rates](results/controlled_test/figures/test_tpr.png).

**Talking points:**

- Choose thresholds on validation, then freeze and apply them to test.
- For Cohere, catch rate falls from about 92% to 68% when its text is excluded from training.
- A threshold targeting 5% human false positives on validation does not guarantee 5% on test.
- These detectors have different observed test false-positive rates. This is not an exactly matched-FPR comparison.
- Keep these numbers separate from predictions at threshold 0.5 and from test ROC-based TPR at 5% FPR.

**Evidence:** [Test results](results/controlled_test/test_results.csv), fields `seen_tpr_fixed`, `unseen_tpr_fixed`, and `unseen_fpr_fixed`; [frozen method](results/controlled_test/frozen_method.json).

**Transition:** "What can we conclude, and how far does that conclusion extend?"

## Slide 8: What we learned and what remains uncertain

**Purpose:** Answer the title question and set the limits of the evidence.

**On the slide:**

- Our detector recognizes much of the text from excluded AI sources, but performance falls for every source tested.
- The size of that drop depends on the AI source, feature representation, and domain.
- Combined word and character features give the strongest observed unseen performance in this study.
- Limits: four AI sources in one dataset, one training seed, and possible remaining text cues.
- Disclosure: an earlier pipeline evaluated this test split on December 8; the current controlled protocol was frozen before its December 9 test evaluation.

**Suggested visual:** A short conclusion with a separate, compact limitations area. Put repository and contribution details in notes or a backup slide as required by the course.

**Talking points:**

- Close with: "Strong results on familiar AI sources do not guarantee equally strong detection of text from an excluded source."
- Bootstrap intervals do not measure variation from retraining with different seeds.
- The earlier test use limits claims that the split was untouched throughout the project.
- These results do not establish performance on current AI systems or justify treating a detector flag as proof of authorship.

**Evidence:** [Protocol and prior-test-use disclosure](PROTOCOL.md), [test manifest](results/controlled_test/test_manifest.json), [test results](results/controlled_test/test_results.csv).

## Backup slides, outside the eight-minute talk

- Original baseline reproduction and why the controlled protocol changed.
- Full hyperparameter grid, selected C values, training counts, and split details.
- Confusion matrices at threshold 0.5 with explicit actual/predicted labels.
- ROC-based TPR at 5% FPR versus validation-calibrated thresholds.
- Domain sample counts, confidence intervals, and additional validation error examples.
- Length-only cue analysis and cleanup audit.
- Contributions, AI assistance disclosure, repository link, and references.

## Editing notes

- Assign presenters and handoffs after agreeing on slide content. Each member should explain their contribution.
- Prefer one main exhibit per results slide. Keep slides 4–6 central to the talk.
- Use the same AI-source order and seen/unseen colors throughout.
- Define "unseen" as excluded from training and tuning. Use "AI model" in audience-facing wording.
- Keep the dataset's source names as recorded. Avoid implying that results characterize current versions of those systems.
- Label each exhibit validation or test. Keep error inspection examples from validation.
- State gaps as AUROC points and explain any multiplication by 100. Do not call AUROC accuracy or express an absolute gap as a relative percentage reduction.
- The local reference deck is `references/Team 1 ML Final.pptx`. Its task differs from ours; use it as a discussion reference rather than comparing scores.
- Next editing pass: settle the depth of slide 3, choose the validation excerpt for slide 6, and decide whether slide 7 fits comfortably in rehearsal.
