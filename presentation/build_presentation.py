"""Rebuild the presentation and its figures from the saved test results.

Run: MPLCONFIGDIR=/tmp/ai-text-mpl .venv/bin/python presentation/build_presentation.py
No training, inference, or network access is performed.
"""
from pathlib import Path
import csv
import html
import json
import os
import re

os.environ.setdefault('MPLCONFIGDIR', '/tmp/ai-text-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'presentation'
ASSETS = OUT / 'assets'
ASSETS.mkdir(exist_ok=True)
NAMES = ['ChatGPT', 'Davinci', 'Cohere', 'Dolly']
KEYS = [x.lower() for x in NAMES]
SEEN, UNSEEN, INK, MUTED = '#147D79', '#D46746', '#152B3C', '#687989'
rows = list(csv.DictReader((ROOT / 'results/controlled_test/test_results.csv').open()))
domains = list(csv.DictReader((ROOT / 'results/controlled_test/test_per_domain.csv').open()))
by = {(r['features'], r['generator']): r for r in rows}
combined = [by['combined', k] for k in KEYS]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 15,
                     'text.color': INK, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': INK,
                     'axes.edgecolor': '#CCD5DC', 'svg.fonttype': 'none'})


def finish(fig, name):
    for ax in fig.axes:
        ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(ASSETS / f'{name}.svg', bbox_inches='tight', transparent=True)
    fig.savefig(ASSETS / f'{name}.png', bbox_inches='tight', dpi=180, transparent=True)
    plt.close(fig)


# Paired scores plus the paired bootstrap gap intervals. Axes deliberately truncated.
fig, (ax, gap) = plt.subplots(1, 2, figsize=(13.5, 4.7), gridspec_kw={'width_ratios': [1.6, 1]})
y = np.arange(4)
for i, r in enumerate(combined):
    a, b = float(r['seen_auroc']), float(r['unseen_auroc'])
    ax.plot([b, a], [i, i], color='#CBD5DC', lw=4, zorder=1)
    ax.scatter([a, b], [i, i], color=[SEEN, UNSEEN], s=105, zorder=2)
    ax.annotate(f'{a:.4f}', (a, i), xytext=(0, 12), textcoords='offset points', ha='center', color=SEEN, fontsize=12)
    ax.annotate(f'{b:.4f}', (b, i), xytext=(0, -23), textcoords='offset points', ha='center', color=UNSEEN, fontsize=12)
    v, lo, hi = [float(r[k]) * 100 for k in ['gap_auroc', 'gap_auroc_ci_low', 'gap_auroc_ci_high']]
    gap.errorbar(v, i, xerr=[[v-lo], [hi-v]], fmt='o', color=UNSEEN, capsize=5, lw=2, markersize=8)
    gap.text(hi + .16, i, f'{v:.2f}', va='center', fontsize=13)
ax.set(yticks=y, yticklabels=NAMES, xlim=(.875, 1.008), ylim=(3.6, -.6), xlabel='Test AUROC · axis starts at 0.875')
gap.set(yticks=y, yticklabels=[], xlim=(0, 7.2), ylim=(3.6, -.6), xlabel='Drop in AUROC × 100')
ax.set_title('Seen versus unseen', loc='left', pad=24, fontsize=17, color=INK)
gap.set_title('Drop with 95% paired interval', loc='left', pad=24, fontsize=17, color=INK)
for a in [ax, gap]:
    a.grid(axis='x', alpha=.2)
    a.set_axisbelow(True)
    a.tick_params(length=0, pad=10)
fig.tight_layout(w_pad=3)
finish(fig, 'main_results')

fig, ax = plt.subplots(figsize=(12.5, 4.7))
for offset, feat, label, color in [(-.17, 'word', 'Word only', '#8A99A5'), (0, 'char', 'Character only', SEEN), (.17, 'combined', 'Combined', '#4265A5')]:
    vals = [float(by[feat, k]['unseen_auroc']) for k in KEYS]
    ax.scatter(vals, y + offset, s=100, color=color, label=label)
    for i, v in enumerate(vals):
        ax.text(v + .002, i + offset, f'{v:.4f}', va='center', fontsize=11, color=color)
ax.set(yticks=y, yticklabels=NAMES, ylim=(3.5, -.6), xlim=(.85, 1.012), xlabel='Unseen test AUROC · axis starts at 0.85')
ax.grid(axis='x', alpha=.2)
ax.set_axisbelow(True)
ax.legend(loc='lower right', frameon=False, ncol=3, bbox_to_anchor=(1, 1.01), fontsize=13)
ax.tick_params(length=0, pad=10)
fig.tight_layout()
finish(fig, 'feature_ablation')

domain_keys = ['arxiv', 'reddit', 'wikihow', 'wikipedia']
dby = {(r['generator'], r['domain']): r for r in domains if r['features'] == 'combined'}
matrix = np.array([[float(dby[k, d]['unseen_auroc']) for k in KEYS] for d in domain_keys])
fig, ax = plt.subplots(figsize=(8.6, 5.5))
im = ax.imshow(matrix, cmap='YlGnBu', vmin=.7, vmax=1, aspect='auto')
for i, d in enumerate(domain_keys):
    for j, k in enumerate(KEYS):
        r = dby[k, d]
        ax.text(j, i-.08, f'{matrix[i,j]:.3f}', ha='center', va='center', fontsize=19, weight='bold', color='white' if matrix[i,j]>.87 else INK)
        ax.text(j, i+.24, f"n={int(r['n_human'])+int(r['n_ai'])}", ha='center', va='center', fontsize=10, color='white' if matrix[i,j]>.87 else INK)
ax.set(xticks=range(4), xticklabels=NAMES, yticks=range(4), yticklabels=['arXiv', 'Reddit', 'wikiHow', 'Wikipedia'])
ax.tick_params(length=0, pad=12)
for s in ax.spines.values(): s.set_visible(False)
fig.colorbar(im, ax=ax, fraction=.035, pad=.04, label='Unseen test AUROC')
fig.tight_layout()
finish(fig, 'domain_results')

fig, ax = plt.subplots(figsize=(12.5, 4.7))
x = np.arange(4)
for off, field, color, label in [(-.18, 'seen_tpr_fixed', SEEN, 'Seen'), (.18, 'unseen_tpr_fixed', UNSEEN, 'Unseen')]:
    vals = [float(r[field])*100 for r in combined]
    bars = ax.bar(x+off, vals, width=.32, color=color, label=label)
    ax.bar_label(bars, labels=[f'{v:.1f}%' for v in vals], padding=6, fontsize=14)
ax.set(xticks=x, xticklabels=NAMES, ylim=(0, 110), yticks=[0,25,50,75,100], ylabel='AI passages caught (%)')
ax.grid(axis='y', alpha=.18)
ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=2, loc='upper right', bbox_to_anchor=(1,1.13))
ax.tick_params(length=0, pad=10)
fig.tight_layout()
finish(fig, 'catch_rates')

# Native HTML/CSS versions of the same charts for conversion into editable slides.
def esc(s): return html.escape(str(s), quote=True)
def source(text): return f'<footer>{text}</footer>'
def header(n, title, subtitle):
    return f'<div class="top">CSCI 3345 · AI-TEXT DETECTION</div><div class="page-number">{n:02d} / 08</div><h2>{title}</h2><p class="sub">{subtitle}</p>'
def page(n, title, body, notes):
    return f'<section class="slide" data-document-role="page" data-label="{esc(title)}" data-speaker-notes="{esc(notes)}">{body}</section>'
def pill(text, color=SEEN): return f'<span class="key" style="color:{color}">● {text}</span>'
def score_table():
    s = '<div class="score-head"><span>AI source</span><span>Test AUROC · 0.85–1.00</span><span>Drop × 100 [95% CI]</span></div>'
    for name, r in zip(NAMES, combined):
        a,b = float(r['seen_auroc']),float(r['unseen_auroc'])
        left=(b-.85)/.15*100; right=(a-.85)/.15*100
        vals=[float(r[k])*100 for k in ['gap_auroc','gap_auroc_ci_low','gap_auroc_ci_high']]
        s+=f'<div class="score-row"><b>{name}</b><div class="track"><i style="left:{left}%;width:{right-left}%"></i><em class="dot unseen" style="left:{left}%"></em><em class="dot seen" style="left:{right}%"></em><small class="label unseen-text" style="left:{left}%">{b:.4f}</small><small class="label seen-text" style="left:{right}%">{a:.4f}</small></div><strong>{vals[0]:.2f} <small>[{vals[1]:.2f}, {vals[2]:.2f}]</small></strong></div>'
    return s

pages=[]
pages.append(page(1, "Can AI-text detectors recognize text from models they haven't seen?", '''<div class="top">CSCI 3345 · FINAL PROJECT</div><div class="cover-mark">HUMAN / AI</div><h1>Can AI-text detectors<br>recognize text from models<br>they haven't seen?</h1><p class="cover-sub">Testing how training data affects human/AI classification</p><div class="cover-authors">Austin Chan-Orsini &amp; Nathan Thai<br><span>December 2026</span></div><div class="cover-line"></div>''', "30 seconds. A detector may encounter text from an AI model absent from its training data. We compare the same detection task with and without text from that model. Detection remains strong for some sources, but excluding a source consistently reduces performance in this study. Names from references/Baseline Checkpoint Revised.docx. Transition: Here's how we make that comparison."))
pages.append(page(2,'How we test an unseen AI model', header(2,'How we test an unseen AI model','Leave out one source, then evaluate both detectors on the same passages')+'''
<div class="paths"><div><h3 class="seen-text">Seen</h3><p>Human text + all four AI sources</p><div class="sources">ChatGPT &nbsp; Davinci &nbsp; Cohere &nbsp; Dolly</div><div class="stem"></div><div class="detector">Train seen detector</div></div><div><h3 class="unseen-text">Unseen · Cohere example</h3><p>Same humans + three AI sources</p><div class="sources">ChatGPT &nbsp; Davinci &nbsp; <s>Cohere</s> &nbsp; Dolly</div><div class="stem"></div><div class="detector">Train unseen detector</div></div></div>
<div class="evaluation">Same test population: human passages + Cohere passages</div><p class="under">Repeat with each AI source excluded in turn</p><div class="data-strip"><b>57,213 passages</b><span>arXiv · Reddit · wikiHow · Wikipedia</span><span>Related passages stay in one split</span></div>'''+source('Source: M4 subset and controlled protocol · Binary human/AI classification'), "60 seconds. M4 supplies paired human and AI passages. Source labels are ChatGPT, Davinci, Cohere and Dolly; these results do not describe current product versions. Seen means examples from the target source are present in training. Unseen excludes target outputs from training and tuning. Both detectors use identical evaluation rows. Whole passage groups stay in one split. Equal budgets mean the mix of included AI sources also changes. Sources: PROTOCOL.md; PROJECT_ROADMAP.md. Transition: We use a simple detector so we can study this change directly."))
pages.append(page(3,'Our detector and experimental controls',header(3,'Our detector and experimental controls','A transparent baseline with matched training budgets')+'''
<div class="pipeline"><div><b>Text passage</b><small>Normalize punctuation spacing</small></div><span>→</span><div><b>TF-IDF features</b><small>Words + character sequences</small></div><span>→</span><div><b>Logistic regression</b><small>Human / AI score</small></div></div>
<div class="controls"><div><h3>Same training budget</h3><p>8,388 human + 8,388 AI passages<br>Identical human rows in every comparison</p><h3>Same cleanup</h3><p>Apply punctuation-spacing rules to both classes</p></div><div><h3>Source-only tuning</h3><p>Choose regularization without the excluded source<br>Use the same selected C for each pair</p><h3>Feature ablation</h3><p>Word only · Character only · Combined</p></div></div>'''+source('Source: Controlled protocol and cleanup audit · Seed 42 · 16,776 training passages per detector'), "70 seconds. Word TF-IDF captures words and short phrases; character TF-IDF captures short character sequences within word boundaries. Logistic regression learns weights and produces an AI score; calibration is not established. Cleanup treats humans and AI identically and addresses a known formatting shortcut, but cannot remove every possible cue. Match class balance and total training size. Tune C using only the other three AI sources, then apply that C to both paired detectors. C candidates are 0.3, 1, 3, 10, 30 and 100. Sources: PROTOCOL.md and results/controlled_validation/cleanup_audit.json. Transition: What happens on the test set?"))
pages.append(page(4,'Detection drops for every excluded AI source',header(4,'Detection drops for every excluded AI source','Combined word + character features · Frozen test evaluation')+f'<div class="legend">{pill("Seen")}{pill("Unseen",UNSEEN)}</div>'+score_table()+'''<div class="takeaway">ChatGPT has the smallest drop; Cohere has the largest</div><p class="fine">AUROC measures ranking across thresholds. The plotted score axis starts at 0.85.</p>'''+source('Source: Controlled test results · 95% paired passage-group bootstrap intervals, 1,000 replicates'), "75 seconds. AUROC measures the probability that an AI passage receives a higher score than a human passage, with ties handled conventionally. It is not accuracy. Combined test seen/unseen values are ChatGPT 0.9953/0.9894, Davinci 0.9751/0.9330, Cohere 0.9841/0.9279 and Dolly 0.9429/0.8955. Drops multiplied by 100 are 0.59, 4.21, 5.63 and 4.74. All paired gap intervals are above zero. Bootstrap intervals describe evaluation-sample variability conditional on fitted detectors, not retraining variability. Source: results/controlled_test/test_results.csv. Transition: Does the kind of feature change transfer?"))

ab='<div class="legend">'+pill('Word only','#8A99A5')+pill('Character only',SEEN)+pill('Combined','#4265A5')+'</div><div class="ablation">'
for name,k in zip(NAMES,KEYS):
    ab+=f'<div class="ab-group"><h3>{name}</h3>'
    for feat,label,color in [('word','Word','#8A99A5'),('char','Char',SEEN),('combined','Both','#4265A5')]:
        v=float(by[feat,k]['unseen_auroc'])
        ab+=f'<div class="ab-row"><span>{label}</span><div style="width:{(v-.8)/.2*245:.1f}px;background:{color}"></div><b>{v:.4f}</b></div>'
    ab+='</div>'
ab+='</div><p class="fine">Bar lengths show AUROC above 0.80; all panels use the same scale.</p><div class="takeaway">Combined features give the highest observed unseen AUROC for all four sources</div>'
pages.append(page(5,'Which text features transfer best?',header(5,'Which text features transfer best?','Unseen test AUROC · Word-only, character-only and combined representations')+ab+source('Source: Controlled test results · Descriptive comparison; no paired significance test across feature sets'), "55 seconds. Character-only features outperform word-only features for each source in these test results. Combining both gives the highest observed unseen AUROC for each source. Character patterns add useful information beyond word patterns in this dataset. Avoid interpreting these comparisons as a proved difference between feature configurations. A small seen/unseen gap alone does not make a detector better: absolute performance matters too. Source: results/controlled_test/test_results.csv, all 12 configurations. Transition: Aggregate scores also hide domain differences."))

heat='<table class="heat"><thead><tr><th></th>'+''.join(f'<th>{n}</th>' for n in NAMES)+'</tr></thead><tbody>'
for i,d in enumerate(domain_keys):
    heat+=f'<tr><th>{["arXiv","Reddit","wikiHow","Wikipedia"][i]}</th>'
    for k in KEYS:
        r=dby[k,d]; v=float(r['unseen_auroc']); alpha=.12+.78*(v-.7)/.3
        heat+=f'<td style="background:rgba(20,125,121,{alpha:.3f});color:{"white" if v>.89 else INK}"><b>{v:.3f}</b><small>n={int(r["n_human"])+int(r["n_ai"])}</small></td>'
    heat+='</tr>'
heat+='</tbody></table>'
example='We find a characteristic observable signature of preferred frame effects in relativistic binary pulsars.'
pages.append(page(6,'Scientific text exposes a larger weakness',header(6,'Scientific text exposes a larger weakness','Combined features · Unseen test AUROC by domain')+'<div class="domain-layout">'+heat+f'''<aside><div class="eyebrow">VALIDATION ERROR EXAMPLE</div><h3>AI text predicted human</h3><blockquote>“{example}”</blockquote><p>Cohere · arXiv<br>AI score: 0.001</p><small>Excerpt only. The example does not establish why the detector failed.</small></aside></div><div class="takeaway">arXiv is the weakest domain for Davinci, Cohere and Dolly</div>'''+source('Sources: Controlled test domain results; validation error examples · n = human + AI passages'), "60 seconds. Domain scores are test results. arXiv has unseen combined AUROC around 0.782 for Davinci, 0.773 for Cohere and 0.755 for Dolly. ChatGPT remains much stronger there. Each heatmap cell includes the total human-plus-AI passage count; subgroup populations differ. The error excerpt is explicitly from validation and shows a Cohere scientific passage scored 0.001 by the unseen detector, so it is missed at threshold 0.5. Describe the observed failure without inferring the detector's reasoning. Sources: results/controlled_test/test_per_domain.csv and results/controlled_validation/error_examples.md, Cohere held out, first missed AI passage. Transition: What does this mean at a fixed flagging threshold?"))

bars='<div class="legend">'+pill('Seen')+pill('Unseen',UNSEEN)+'</div><div class="catch-chart">'
for n,r in zip(NAMES,combined):
    bars+='<div class="catch-group"><div class="bar-pair">'
    for field,color in [('seen_tpr_fixed',SEEN),('unseen_tpr_fixed',UNSEEN)]:
        v=float(r[field])*100
        bars+=f'<div class="catch-bar" style="height:{v*2.1}px;background:{color}"><b>{v:.1f}%</b></div>'
    bars+=f'</div><h3>{n}</h3><small>Unseen human FPR: {float(r["unseen_fpr_fixed"])*100:.1f}%</small></div>'
bars+='</div><div class="takeaway">Cohere catch rate falls from 92.1% to 68.2%</div><p class="fine">Thresholds target ≤5% human false positives on validation. Test false-positive rates differ.</p>'
pages.append(page(7,'How much AI text do we catch?',header(7,'How much AI text do we catch?','Test catch rates at thresholds chosen on validation, then frozen')+bars+source('Source: Controlled test results · Combined features · Bar heights start at 0%'), "55 seconds. Thresholds are chosen per detector using validation humans to target at most 5% false positives. Freeze them and measure the outcomes on test. Catch rate is AI recall, the fraction of AI passages flagged. Cohere falls from 92.1% to 68.2%. Unseen human false-positive rates are 5.7%, 6.6%, 5.6% and 6.5% for ChatGPT, Davinci, Cohere and Dolly. The seen human rates are 6.3%, 6.2%, 6.2% and 6.2%. These are not exactly matched test FPRs. These results differ from both threshold-0.5 confusion matrices and test ROC-based TPR at 5% FPR. Sources: results/controlled_test/test_results.csv, *_tpr_fixed and *_fpr_fixed; frozen_method.json. Transition: What can we conclude?"))
pages.append(page(8,'What we learned',header(8,'What we learned','Recognition transfers, but its reliability depends on the source and domain')+'''<div class="conclusion"><div><h3>Excluding a source reduces performance</h3><p>All four sources show a test AUROC drop.</p><h3>Combined features perform best here</h3><p>Word + character features give the strongest observed unseen scores.</p><div class="closing">Strong results on familiar sources do not guarantee equally strong detection of an excluded source.</div></div><aside><h3>Limits of this study</h3><p>Four AI sources in one dataset<br>One training seed<br>Possible remaining text cues</p><h3>Test-use disclosure</h3><p>An earlier pipeline evaluated this split on Dec. 8. We froze the controlled method before its Dec. 9 evaluation.</p></aside></div><div class="repo">github.com/austinchan-orsini/ai-text-detection</div>'''+source('Sources: Controlled protocol and test manifest · AI assistance used in code, analysis and presentation preparation; team review required'), "45 seconds. Answer the title: yes, the detector recognizes much of the text from excluded AI sources, but performance falls for all four. The gap varies by AI source, feature representation and domain. This study uses one dataset and one training seed. The bootstrap intervals do not cover retraining variability. Disclose earlier test use by a different pipeline on December 8, commit 8030282; this controlled method was frozen before its December 9 evaluation. Do not claim the test split was untouched throughout the project or generalize to current AI systems. AI assistance helped with code, analysis and this presentation; team members must verify claims and describe their own contributions. Sources: PROTOCOL.md; results/controlled_test/test_manifest.json; repository remote. End on the main implication."))

notes_path = OUT / 'speaker-notes.md'
if notes_path.exists():
    notes_sections = re.findall(
        r'^### Slide (\d+):[^\n]*\n(.*?)(?=^### Slide |^## |\Z)',
        notes_path.read_text(), flags=re.MULTILINE | re.DOTALL,
    )
    if [int(number) for number, _ in notes_sections] != list(range(1, 9)):
        raise ValueError('speaker-notes.md must contain slides 1 through 8 in order')
    for i, (_, notes) in enumerate(notes_sections):
        notes = notes.strip().replace('**', '')
        pages[i] = re.sub(r'data-speaker-notes="[^"]*"',
                          lambda _: f'data-speaker-notes="{esc(notes)}"', pages[i], count=1)

css='''*{box-sizing:border-box}body{margin:0;background:#dce3e8;color:#152B3C;font-family:Arial,Helvetica,sans-serif}.slide{width:1280px;height:720px;padding:40px 64px;position:relative;background:#F7F9FA;overflow:hidden;margin:24px auto;break-after:page}.top{position:relative;font-size:14px;letter-spacing:2px;font-weight:700;color:#687989}.top span{position:absolute;right:0;top:0;letter-spacing:0;font-weight:400}.page-number{position:absolute;left:1140px;top:40px;width:76px;font-size:14px;color:#687989;text-align:right}h1{font-size:55px;line-height:1.14;letter-spacing:-1.6px;margin:95px 0 25px;font-weight:700}h2{font-size:37px;letter-spacing:-.8px;margin:32px 0 12px;line-height:1.12}h3{font-size:25px;margin:0 0 12px}p{font-size:22px;line-height:1.45;margin:8px 0 20px}.sub{font-size:21px;color:#687989;margin:0 0 30px}footer{position:absolute;left:64px;right:64px;bottom:25px;font-size:12px;line-height:1.4;color:#687989;border-top:1px solid #dbe2e7;padding-top:12px}.cover-mark{position:absolute;right:64px;top:42px;color:#147D79;font-size:16px;letter-spacing:2px}.cover-sub{font-size:25px;color:#687989}.cover-authors{font-size:22px;line-height:1.7;margin-top:52px}.cover-authors span{font-size:18px;color:#687989}.cover-line{position:absolute;left:64px;bottom:55px;width:140px;height:6px;background:#147D79}.paths{display:flex;gap:70px;text-align:center;margin-top:45px}.paths>div{width:50%}.paths p{font-size:22px}.sources{font-size:18px;padding:17px 0;border-top:1px solid #CCD5DC;border-bottom:1px solid #CCD5DC}.sources s{color:#D46746}.stem{height:22px;width:2px;background:#CCD5DC;margin:auto}.detector{background:#e8eef1;padding:15px;font-size:23px;font-weight:700}.evaluation{background:#152B3C;color:white;text-align:center;padding:18px;font-size:24px;margin-top:25px}.under{text-align:center;font-size:18px;color:#687989;margin-top:12px}.data-strip{display:flex;justify-content:space-between;border-top:1px solid #CCD5DC;padding-top:18px;margin-top:28px;font-size:16px}.pipeline{display:flex;align-items:center;justify-content:space-between;margin:44px 0 42px}.pipeline>div{border-bottom:4px solid #147D79;padding:12px 0 20px;min-width:280px}.pipeline b{font-size:25px;display:block}.pipeline small{display:block;font-size:17px;color:#687989;margin-top:10px}.pipeline>span{font-size:29px;color:#687989}.controls{display:flex;gap:70px}.controls>div{width:50%}.controls h3{font-size:24px;margin:0 0 7px}.controls p{font-size:20px;margin-bottom:25px}.seen-text{color:#147D79}.unseen-text{color:#D46746}.legend{display:flex;gap:30px;margin:10px 0 18px}.key{font-size:18px}.score-head,.score-row{display:grid;grid-template-columns:135px 650px 1fr;align-items:center;gap:35px}.score-head{color:#687989;font-size:15px;border-bottom:1px solid #CCD5DC;padding:8px 0 18px}.score-row{height:68px;font-size:23px}.score-row strong{font-size:23px;font-weight:500}.score-row strong small{font-size:17px;color:#687989}.track{height:1px;position:relative;background:#e0e5e9;width:570px}.track i{position:absolute;height:4px;background:#b9c7d0;top:-2px}.dot{position:absolute;width:15px;height:15px;border-radius:100%;top:-7px;transform:translateX(-50%)}.seen{background:#147D79}.unseen{background:#D46746}.label{position:absolute;transform:translateX(-50%);font-size:16px;white-space:nowrap}.label.seen-text{top:-31px}.label.unseen-text{top:13px}.takeaway{font-size:24px;font-weight:700;border-top:1px solid #CCD5DC;padding-top:20px;margin-top:20px;color:#147D79}.takeaway span{float:right;color:#D46746}.fine{font-size:16px;color:#687989;margin-top:13px}.ablation{display:grid;grid-template-columns:1fr 1fr;gap:28px 70px;margin-top:25px}.ab-group h3{font-size:23px}.ab-row{display:flex;align-items:center;height:38px;gap:12px}.ab-row>span{width:45px;font-size:16px;color:#687989}.ab-row>div{height:14px}.ab-row>b{font-size:18px;font-weight:500}.domain-layout{display:flex;gap:38px;align-items:flex-start;margin-top:38px}.heat{border-collapse:separate;border-spacing:5px;width:740px}.heat th{font-size:18px;font-weight:500;text-align:left}.heat thead th{text-align:center;height:36px}.heat td{text-align:center;width:130px;height:70px}.heat td b{font-size:25px}.heat td small{display:block;font-size:13px;margin-top:4px}aside{border-left:3px solid #D46746;padding:8px 0 4px 24px}.domain-layout aside{width:330px}.eyebrow{font-size:12px;letter-spacing:1.2px;color:#D46746;margin-bottom:15px}.domain-layout h3{font-size:23px}blockquote{font-size:21px;line-height:1.4;margin:22px 0}.domain-layout aside p{font-size:18px}.domain-layout aside small{font-size:14px;color:#687989}.catch-chart{display:flex;justify-content:space-around;height:280px;margin-top:20px;border-bottom:1px solid #CCD5DC}.catch-group{text-align:center;width:240px}.bar-pair{height:225px;display:flex;align-items:flex-end;justify-content:center;gap:18px}.catch-bar{position:relative;width:60px}.catch-bar b{position:absolute;top:-27px;left:50%;transform:translateX(-50%);font-size:20px;white-space:nowrap}.catch-group h3{font-size:22px;margin:13px 0 8px}.catch-group small{font-size:15px;color:#687989}.conclusion{display:flex;gap:65px;margin-top:48px}.conclusion>div{width:680px}.conclusion h3{font-size:26px;margin-bottom:10px}.conclusion p{font-size:21px;margin-bottom:30px}.conclusion aside{width:370px}.conclusion aside h3{font-size:23px}.conclusion aside p{font-size:19px;line-height:1.6}.closing{font-size:28px;line-height:1.3;color:#147D79;margin-top:30px}.repo{font-size:17px;color:#687989;position:absolute;bottom:94px;left:64px}@page{size:1280px 720px;margin:0}@media print{body{background:white}.slide{margin:0}}'''
document='<!doctype html><html lang="en"><head><meta charset="utf-8"><title>AI-text detection · Final presentation</title><style>'+css+'</style></head><body>'+''.join(pages)+'</body></html>'
(OUT/'slides.html').write_text(document)
interactive='''<style>@media screen{body{background:#152B3C;overflow:hidden}.slide{display:none;margin:0;position:absolute;top:50%;left:50%;transform:translate(-50%,-50%) scale(var(--scale,1));transform-origin:center}.slide.active{display:block}.hint{position:fixed;bottom:6px;right:12px;font:12px Arial;color:#a7b9c7}}@media print{.hint{display:none}.slide{display:block!important}}</style><div class="hint">← → slides · F fullscreen · N speaker notes</div><script>let i=0;const s=[...document.querySelectorAll('.slide')];function show(){s.forEach((e,j)=>e.classList.toggle('active',i===j));document.documentElement.style.setProperty('--scale',Math.min(innerWidth/1280,innerHeight/720)*.98)}addEventListener('resize',show);addEventListener('keydown',e=>{if(['ArrowRight','PageDown',' '].includes(e.key)){i=Math.min(i+1,s.length-1);e.preventDefault()}if(['ArrowLeft','PageUp'].includes(e.key))i=Math.max(i-1,0);if(e.key==='Home')i=0;if(e.key==='End')i=s.length-1;if(e.key.toLowerCase()==='f')document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();if(e.key.toLowerCase()==='n')alert(s[i].dataset.speakerNotes);show()});show();</script>'''
(OUT/'present.html').write_text(document.replace('</body>',interactive+'</body>'))
(OUT/'speaker-notes.txt').write_text('\n\n'.join(f"SLIDE {i+1}: {html.unescape(p.split('data-label=\"')[1].split('\"')[0])}\n{html.unescape(p.split('data-speaker-notes=\"')[1].split('\"')[0])}" for i,p in enumerate(pages)))
(OUT/'chart-data.json').write_text(json.dumps({'test_results':rows,'test_domain_results':domains},indent=2))
print('Built 8 slides, speaker notes, chart data, and 4 SVG/PNG figure pairs in presentation/.')
