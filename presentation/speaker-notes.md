# Speaker notes

## Can AI-text detectors recognize text from models they haven't seen?

Eight-slide script. Target 7:30 of speaking, leaving about 30 seconds for pauses and handoffs. Treat this as rehearsal wording and adjust it to your own voice.

### Slide 1: Research question

**Time: 0:00–0:30**

Our project asks whether an AI-text detector can recognize text from models it hasn't seen during training.

A detector might do well on familiar examples, but we wanted to know how much that depends on which AI sources appear in its training data.

We tested this by including or excluding one source at a time. Across all four sources, exclusion reduced detection performance, although the size of that drop varied considerably.

Here's how we set up that comparison.

### Slide 2: How we test an unseen AI model

**Time: 0:30–1:30**

We use a subset of M4 containing about 57,000 passages. It includes human writing and AI text from ChatGPT, Davinci, Cohere, and Dolly, across four domains: scientific papers, Reddit, wikiHow, and Wikipedia.

Take Cohere as an example. The seen detector trains on human passages and text from all four AI sources. The unseen detector trains on the same human passages, but we remove Cohere's text and sample more from the remaining sources to keep the training budget equal.

We then test both detectors on exactly the same passages: human writing plus Cohere text only. AI text from the other three sources is excluded from this particular test comparison.

We repeat that process for each source. We also keep each human passage and its related AI versions together when splitting the data, so paired versions don't cross between training and evaluation.

### Slide 3: Our detector and experimental controls

**Time: 1:30–2:40**

Our detector uses TF-IDF features and logistic regression. Word features represent words and short phrases. Character features represent short sequences within words. Logistic regression learns weights over those features and assigns each passage an AI score.

We made several controls explicit. First, we apply the same punctuation-spacing cleanup to human and AI text. We found formatting differences that could give the detector an easy shortcut, so we wanted to reduce that cue.

Second, every training set contains exactly 8,388 human passages and the same number of AI passages. The human rows stay identical across the comparisons.

Third, we tune regularization using only the other AI sources. The excluded source has no role in choosing that setting, and both detectors in a pair use the same selected value.

Finally, we compare word-only, character-only, and combined features. This lets us ask whether the representation affects how well detection transfers.

### Slide 4: Detection drops for every excluded AI source

**Time: 2:40–3:55**

This is our main result on the test split, using combined word and character features. Green shows the seen detector, and orange shows the unseen detector.

The measure is AUROC, which describes how well the detector ranks AI passages above human passages across possible thresholds. Higher is better, and one is perfect ranking. It isn't the fraction of passages classified correctly.

For every source, the orange point falls below the green point. ChatGPT has the smallest drop, from about 0.995 to 0.989. Cohere has the largest, from about 0.984 to 0.928. Davinci and Dolly also show clear declines.

The right column gives each gap multiplied by 100, along with a 95% interval. We estimated these intervals by resampling whole passage groups 1,000 times, using the same resampled groups for both detectors. Every interval stays above zero.

These intervals describe variation in the evaluation sample. They don't measure how much the results would change if we retrained with different random seeds.

### Slide 5: Which text features transfer best?

**Time: 3:55–4:50**

Next, we compare the three feature representations, looking only at the unseen detectors' test AUROC.

Combined word and character features have the highest observed score for every source. Character-only features also score above word-only features, although the difference is extremely small for ChatGPT.

Cohere shows a larger contrast. Word-only AUROC is about 0.884, compared with about 0.925 for characters and 0.928 for the combined representation.

This suggests that character patterns provide useful information beyond the word features in this dataset. Combining both helps, but it doesn't eliminate the loss from excluding a source.

These are observed comparisons. We haven't run a separate paired significance test between feature sets.

### Slide 6: Scientific text exposes a larger weakness

**Time: 4:50–5:50**

The overall scores also hide differences between domains. This heatmap shows unseen test AUROC using combined features. Each cell includes its total number of human and AI passages.

For Davinci, Cohere, and Dolly, arXiv is the weakest domain. Their scores there are about 0.78, 0.77, and 0.76, considerably below their scores on several other domains. ChatGPT remains strong on scientific text.

The excerpt on the right is a separate example from validation. Cohere produced this scientific passage, but the unseen detector assigned it an AI score of only 0.001, so it classified the passage as human at the 0.5 threshold.

This makes the failure concrete, but the excerpt alone can't tell us why the detector made that decision.

### Slide 7: How much AI text do we catch?

**Time: 5:50–6:45**

AUROC summarizes ranking, but actually flagging text requires a threshold.

For each detector, we chose a threshold on validation humans that falsely flagged at most 5% of them. We then froze that threshold and applied it to the test set.

These bars show the fraction of AI passages caught. For Cohere, the seen detector catches about 92%, while the unseen detector catches about 68%. That makes the effect of excluding its text from training easier to interpret.

The labels below show the unseen detectors' actual human false-positive rates on test. They range from about 5.6% to 6.6%. Targeting 5% on validation doesn't guarantee the same rate on test, so these aren't comparisons at exactly equal test false-positive rates.

### Slide 8: What we learned

**Time: 6:45–7:30**

Our answer is that detection does transfer to excluded AI sources, but performance falls for every source we tested. The size of that drop depends on the source, domain, and feature representation. Combined word and character features perform best in our comparisons.

Our scope is limited to four sources in one dataset and one training seed. Formatting or length cues may also remain.

We should also disclose that an earlier pipeline evaluated this test split on December 8. We froze the current controlled method before its December 9 evaluation.

The main takeaway is that strong results on familiar AI sources don't guarantee equally strong detection of an excluded source.

## Rehearsal and questions

- On slide 2, point to the shared test population. Both detectors see human plus target-source test passages only.
- On slide 4, explain one small gap and one large gap rather than reading every value.
- On slide 5, the bars start at AUROC 0.80. On slide 4, the score axis starts at 0.85. Mention the truncated scales if asked about visual size.
- On slide 7, "catch rate" means AI recall. These are thresholds calibrated on validation humans, not threshold 0.5 or thresholds selected using test ROC curves.
- Equal training budgets also change the mix of remaining AI sources. The study measures this inclusion/exclusion comparison, not a pure effect isolated from every other change.
- The source names describe M4's recorded AI outputs. Results don't establish performance on current versions of those systems.
- Assign presenters and contribution statements before rehearsing. AI assistance supported the code, analysis, and presentation preparation; team members should verify the work and describe their own contributions accurately.

## Evidence

- Slides 1–3: [controlled protocol](../PROTOCOL.md) and [dataset inspection](../PROJECT_ROADMAP.md).
- Slides 4–5: [saved test results](../results/controlled_test/test_results.csv).
- Slide 6: [test domain results](../results/controlled_test/test_per_domain.csv) and [validation error examples](../results/controlled_validation/error_examples.md).
- Slide 7: `seen_tpr_fixed`, `unseen_tpr_fixed`, and `unseen_fpr_fixed` in the test results, with thresholds in [the frozen method](../results/controlled_test/frozen_method.json).
- Slide 8: [protocol disclosure](../PROTOCOL.md) and [test manifest](../results/controlled_test/test_manifest.json).
