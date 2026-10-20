<div align="center">

# Automating Hierarchical Analysis of Malicious Activity on Telegram
### An Evaluation of Prompted and Supervised Language Models

**Moisés Fernández** &nbsp;
[**Adrián Girón**](https://orcid.org/0009-0000-2419-3570) &nbsp;
[**Sergio D'Antonio**](https://orcid.org/0000-0001-8320-0902) &nbsp;
[**Ángel Panizo**](https://orcid.org/0000-0002-2195-3527)

Escuela Técnica Superior de Ingeniería de Sistemas Informáticos (ETSISI)<br>
Universidad Politécnica de Madrid (UPM)<br>
Alan Turing St., 28031 Madrid, Spain

`{moises.fernandez, adrian.giron, sergio.dantonio, angel.panizo}@upm.es`

<br>

[![Paper](https://img.shields.io/badge/paper-not%20yet%20public-lightgrey)](#citation)
[![Corpus](https://img.shields.io/badge/corpus-10.5281%2Fzenodo.21339945-1682D4)](https://doi.org/10.5281/zenodo.21339945)
[![Taxonomy](https://img.shields.io/badge/taxonomy-arXiv%3A2606.27111-b31b1b)](https://arxiv.org/abs/2606.27111)
[![Data licence](https://img.shields.io/badge/data-CC%20BY%204.0-brightgreen)](https://creativecommons.org/licenses/by/4.0/)
[![Code licence](https://img.shields.io/badge/code-MIT-brightgreen)](LICENSE)

</div>

---

> **Abstract.** Understanding disinformation campaigns requires more than deciding whether
> a message is false: analysts need to know who spreads it, whether they produced it or
> passed it on, which techniques it uses, whom it attacks and which social vulnerability it
> exploits. Resources that record these judgements together are scarce. We build on a corpus
> of 22,205 Telegram messages from 500 channels linked to disinformation campaigns,
> annotated in four languages by six research teams under a five-section hierarchical
> taxonomy of malicious activity, with up to four annotators per message and their
> disagreements preserved rather than resolved. On this corpus we define an evaluation
> protocol: a held-out set with no channel overlap, a path-based measure that credits
> partial agreement within a branch of the taxonomy, and the level of agreement annotators
> reach with each other under that same measure, so that automatic systems can be read
> against a human reference. We then ask how far current language technology gets in
> automating this kind of analysis, comparing prompted language models at several levels of
> task decomposition, with and without examples, a supervised multilingual classifier
> trained on the corpus, and the combination of the two. Examples in the prompt help
> consistently while decomposition does not, prompted and supervised systems succeed in
> different sections of the taxonomy, and their combination is the strongest system we
> measure. All of them, however, remain well below human agreement, which leaves the corpus
> as an open benchmark for fine-grained, multilingual analysis of malicious activity.

---

This repository holds the code, the run outputs and the evaluation data behind that
comparison. Every number in the paper can be recomputed from here with one command and no
GPU, because the predictions of all 65 runs are included rather than only the scripts that
produced them.

## What is in here

```
data/           the 60-message evaluation set and the supervised label space
scoring/        evaluate.py, the one scorer every number in the paper comes from
systems/        the six prompted configurations, one directory each, plus the shared model wrapper
supervised/     dataset construction and fine-tuning for the XLM-RoBERTa classifier
analysis/       the scripts that turn run outputs into the paper's tables and figures
results/        every prediction of every run: 6 configurations x 2 models x 5 seeds, plus 5 supervised seeds
```

Running the analysis scripts creates an `output/` directory with the tables and figures
they generate. It is not tracked.

## Reproducing the paper

```bash
pip install -r requirements.txt

python analysis/make_tables.py     # every table in the paper
python analysis/make_figures.py    # every figure
python analysis/significance.py    # Welch's t and Holm-corrected p for all 24 comparisons
python analysis/baselines.py       # the trivial baselines and the human agreement ceiling
python analysis/combination_details.py   # the numbers Results quotes outside the tables
python analysis/diagnose_scorer.py       # what the scorer silently drops, as Discussion reports
```

No number in the paper is typed by hand; each is written by one of these scripts.

| Written to | By | What it shows |
|---|---|---|
| `output/tables/main_results.tex` | `make_tables.py` | Every system, section by section |
| `output/tables/reference_points.tex` | `make_tables.py` | Trivial baselines and human agreement |
| `output/tables/combination.tex` | `make_tables.py` | Union against both intersections |
| `output/tables/corpus.tex` | `make_tables.py` | The corpus by contributing team |
| `output/tables/label_prevalence.tex` | `make_tables.py` | How often each first-level label occurs |
| `output/figures/ladder.pdf` | `make_figures.py` | Overall score against cost, by family |
| `output/figures/sections.pdf` | `make_figures.py` | Where the two families fail differently |
| `output/figures/comparison_models_architectures.pdf` | `make_figures.py` | Effect of examples, effect of granularity |

The two corpus tables need the full corpus, which is not redistributed here; the script
says so and skips them rather than writing empty ones.

## The data

The **evaluation set** (`data/test_set.json`) is 60 messages drawn from 32 channels,
balanced across six contributing teams and between malicious and non-malicious, and
selected for high inter-annotator agreement. Each message keeps every annotator's
judgement separately, because a prediction is scored against each annotator in turn
rather than against a resolved consensus.

The **full corpus** of 22,205 annotated messages from 500 channels is published
separately under CC BY 4.0 and is not duplicated here:

> Fernández Fernández et al. (2026). *A Multilingual Telegram Corpus Annotated for
> Malicious-Content Taxonomy (MOISES Project)*. Zenodo.
> https://doi.org/10.5281/zenodo.21339945

Drop its JSON files into `data/corpus/` to rebuild the corpus tables or the supervised
training set. The taxonomy itself comes from De Souza et al. (2026), arXiv:2606.27111.

## The systems

| In the paper | Directory | LLM calls per message |
|---|---|---|
| One agent, zero-shot | `systems/one_agent_zeroshot/` | 1 |
| One agent, few-shot | `systems/one_agent_fewshot/` | 1 |
| One agent per section, zero-shot | `systems/per_section_zeroshot/` | 5 |
| One agent per section, few-shot | `systems/per_section_fewshot/` | 5 |
| Sub-agents, zero-shot | `systems/sub_agents_zeroshot/` | 13 |
| Sub-agents, few-shot | `systems/sub_agents_fewshot/` | 13 |
| Supervised | `supervised/` | 0 |

Each prompted configuration is a `main.py` plus its own `Agents/`, sharing the model
wrapper in `systems/common/`. Every run fixes the seed, the temperature (0.15) and the
maximum output length, so a run can be repeated exactly.

The few-shot systems do not all use the same kind of example, and the difference matters
when reading the results. **Per section** and **sub-agents** use synthetic messages written
for the purpose, kept inside each agent's own branch of the taxonomy. The **one agent**
system cannot reuse them, because one example there has to fill in all five sections of the
same message, so its eight examples are real annotated messages from channels disjoint from
the evaluation set. In every case the examples live in the agent's prompt;
`systems/one_agent_fewshot/examples_provenance.json` records which corpus messages those
eight are, and `analysis/pick_fewshot.py` is the rule that selected them.

## How predictions are scored

A prediction and a reference are both sets of root-to-leaf paths. For one pair,

```
PrefixSim(reference, prediction) = |common prefix| / |reference|
```

so stopping short of the annotator costs something, going deeper than the annotator
costs nothing, and diverging at any level costs everything below it. Where a section
holds several paths, the two sides are matched one to one, and the section score is the
F1 of the soft precision and recall that matching gives. The overall score is the sum of
the five section scores, so it runs from 0 to 5.

## Results at a glance

| System | Overall |
|---|---|
| Best prompted (per section, few-shot, Mistral-24B) | 2.746 ± 0.033 |
| Supervised (XLM-RoBERTa-large) | 2.916 ± 0.088 |
| **Supervised ∪ LLM** | **3.055 ± 0.053** |
| Shared-prefix intersection | 2.314 ± 0.044 |
| Exact intersection | 1.914 ± 0.031 |
| *Human agreement* | *4.577* |

Three things come out of it. Adding examples to the prompt helps in all six comparisons
the design allows. Splitting the work across more agents changes sign when the model
changes, so it supports no general recommendation. And because the two families fail in
different sections, the union of their predictions, with nothing weighted or tuned,
scores higher than either alone, while both intersections score below both parts: what
the combination buys is coverage, not filtering.

Every system remains far from the level at which annotators agree with each other, and
that level is itself measured on the messages they found easiest.

## Caveats worth reading before reusing this

The evaluation set is small and was not drawn at random, so every score here is an
upper bound. Uncertainty is reported across seeds, not across messages, which with sixty
messages is the larger source of doubt. The Feature section is scored over the dimensions
each annotator filled in, so its scores are not comparable with the other four. The
paper's Discussion section states these in full.

## Citation

```bibtex
@article{fernandez2026automating,
  title   = {Automating Hierarchical Analysis of Malicious Activity on Telegram:
             An Evaluation of Prompted and Supervised Language Models},
  author  = {Fern\'andez, Mois\'es and Gir\'on, Adri\'an and D'Antonio, Sergio
             and Panizo-LLedot, \'Angel},
  year    = {2026}
}
```

## Licence

The code in this repository is released under the MIT licence; see [`LICENSE`](LICENSE).
The corpus is CC BY 4.0, from the Zenodo record above, and the evaluation set included
here is a subset of it under the same terms.

## Acknowledgements

Collected and annotated within the MARTINI project (CHIST-ERA-21-OSNEM-004), by research
teams at Universidad Politécnica de Madrid, Universitat de València, Université
Polytechnique Hauts-de-France, Tallinn University, Yasar University and Mykolas Romeris
University.
