# Final presentation

Eight slides for approximately eight minutes, based on the approved [outline](../slide-outline.md).

- [Edit the Canva presentation](https://www.canva.com/d/afOdwUGs2TtIbSr)
- [View the Canva presentation](https://www.canva.com/d/PHKQqFKj2yjL6qk)
- Open `present.html` in a browser for the local slideshow. Use the arrow keys to navigate, F for fullscreen, and N for speaker notes.
- `slides.html` is the static source used for Canva import.
- [speaker-notes.md](speaker-notes.md) contains the full eight-slide rehearsal script, timings, and evidence. The builder embeds those notes in the local slideshow and generates `speaker-notes.txt` from them.
- The existing Canva deck retains its original concise presenter cues. The expanded rehearsal script is in the files above and the local slideshow.
- `assets/` contains four standalone PNG/SVG charts and Canva preview images.
- `chart-data.json` records the saved test-result tables used for the figures.

## Matplotlib notebook

Open [results_figures.ipynb](results_figures.ipynb), select the project Python environment, and run all cells. The executed notebook includes inline previews and exports transparent PNG images at 240 DPI plus SVG versions to [notebook_figures/](notebook_figures/).

The notebook creates the slide 2 seen/unseen training diagram, slide 3 detector pipeline, and every results chart for slides 4–7. Two appendix figures cover all 12 model pairs and the combined models' confusion matrices. Every visual uses Matplotlib. It reads saved test CSVs and does not rerun training or inference. A manifest records source hashes and library versions.

Notebook dependencies are listed in [requirements-figures.txt](requirements-figures.txt). These are optional presentation dependencies, separate from the model-training requirements. In Jupyter or VS Code, use **Run All**. For command-line execution with notebook outputs saved:

```sh
.venv/bin/python -m nbconvert --to notebook --execute --inplace presentation/results_figures.ipynb
```

Notebook images supplement the existing presentation. Running it does not replace Canva's editable chart shapes or the HTML slideshow's chart layouts.

## Rebuild

From the repository root, using Python with Matplotlib and NumPy installed:

```sh
MPLCONFIGDIR=/tmp/ai-text-mpl .venv/bin/python presentation/build_presentation.py
```

This regenerates the local HTML, notes, chart data, and PNG/SVG charts. It reads the existing controlled-test CSVs and does not train models or evaluate the test split again. Rebuilding the local source does not update the Canva design automatically. Edits made in Canva do not update the source script.

The Canva presentation contains editable text and chart marks imported from HTML/CSS. The charts are shapes rather than linked data charts. For a numerical revision, rebuild from the CSVs and reimport the corrected source. PowerPoint/PDF downloads are available from Canva's export controls; those exports have not been inspected here.

## Content checks

- Eight slides and eight sets of speaker notes were returned by Canva after import. All eight final previews were visually reviewed, including corrected headers and footnote spacing.
- Main results, paired gap intervals, feature comparisons, domain scores/counts, and frozen-threshold rates come from `results/controlled_test/`.
- The error excerpt comes from validation and is explicitly labeled that way.
- Final claims include the earlier test-split-use disclosure and one-training-seed limitation.
- Team names come from `references/Baseline Checkpoint Revised.docx`.
- The reference Team 1 presentation remains unchanged. This presentation uses our own experiment and results.

Creation used the presentation skill and the Canva agent guide. The Spaces artifact service created a blank document but rejected artifact preparation, so the completed deck was imported into Canva instead. Earlier Canva drafts were superseded after visual review; the links above identify the corrected version.

Before presenting, assign speaking parts, verify contribution and AI-assistance statements, and rehearse with the actual presentation display.
