# Personalized Outfit Recommendation (ECE 460J Final Project)

Avery Neale, Illango Zaruba, Sivan Syed

Given one clothing item (a top, bottom, or pair of shoes) and a handful of outfits a
user likes, recommend complete outfits that are both **compatible** and **in the user's
style**. Research question: *does adding a user's previous outfit preferences improve
recommendations compared to clothing compatibility alone?*

| Method | What it is |
|---|---|
| Baseline | average pairwise cosine similarity of the three items' ResNet-34 features |
| Model 1 | feed-forward compatibility network on concatenated top/bottom/shoe features (BCE, Adam, early stopping) |
| Model 2 | Model 1 + similarity to a user style vector built from 5 of the user's *training* outfits; weight tuned on validation |

Results, figures and the report draft are in [`results/`](results/) and [`report/`](report/).
`report/report.pdf` is the report draft and `report/presentation_script.pdf` is a timed video script (about 18:45, or about 15:20 without its optional sections). Rebuild either one after editing its Markdown with `python report/build_pdf.py [file.md]`.

### Key result (test set, per-user AUC averaged over 630 users, 95% bootstrap CI)

| candidates the user's real outfits are ranked against | Baseline | Model 1 | Model 2 | Model 2 − Model 1 |
|---|---|---|---|---|
| random item mixes (standard protocol) | 0.584 | 0.781 | 0.782 | +0.001 [−0.002, +0.005] |
| real outfits from *other* users | 0.500 | 0.501 | 0.602 | **+0.102 [+0.096, +0.107]** |
| both | 0.542 | 0.641 | 0.692 | **+0.052 [+0.047, +0.056]** |

Compatibility alone cannot tell a user's outfits apart from other people's good outfits;
five liked outfits can. With a random other user's profile the gain disappears (0.498).

## Setup

Python 3.10+ and a CUDA GPU are recommended; everything also runs on CPU, just more slowly.

```powershell
pip install -r requirements.txt
```

## Reproducing everything

```powershell
python -m outfitrec.download      # ~1.8 GB: Polyvore-U tuples_630 + ResNet-34 features
python -m outfitrec.prepare       # LMDB -> data/processed/resnet34_{top,bottom,shoe}.npy
python -m outfitrec.sweep         # 18-run grid for Model 1 + 4 extra seeds of the best (~30 min on an RTX 3060 Ti)
python -m outfitrec.evaluate      # main experiment + ablations -> results/*.csv, summary.json (~25 min)
python -m outfitrec.figures       # results/figures/*.png
python -m outfitrec.examples      # qualitative example figures for 3 users (needs internet for images)
python -m outfitrec.recommend --user 12 --test-outfit 0 --query top   # top-3 outfits for one item
```

Item images for the example figures are read straight from the image LMDB on Hugging Face
with HTTP range requests (`outfitrec/images.py`), so the 8.7 GB image file never has to be
downloaded. Fetched images are cached in `data/image_cache/`. Alternatively,
`python -m outfitrec.download --images` downloads the whole LMDB.

## Results files

| File | Contents |
|---|---|
| `results/sweep.json`, `sweep_log*.txt` | all Model 1 training runs (validation loss/AUC, best epoch) |
| `results/main_table.csv` | test AUC / NDCG@10 with 95% bootstrap CIs, every method x protocol |
| `results/summary.json` | chosen Model 2 settings, paired Model 2 - Model 1 tests, correlations |
| `results/per_user_test.csv`, `user_analysis.csv` | per-user metrics and style consistency |
| `results/alpha_curves.csv`, `k_sweep.csv`, `ablation_repr_agg.csv`, `seed_variation.csv` | ablations |
| `results/fitb.csv`, `completion.csv` | fill-in-the-blank and conditional-completion results |
| `results/figures/` | report figures |

## Code layout

| File | Purpose |
|---|---|
| `outfitrec/data.py` | paths, tuple loading, feature bank, training-set feature statistics |
| `outfitrec/download.py`, `prepare.py` | fetch the dataset and convert features to numpy |
| `outfitrec/models.py` | cosine baseline and the compatibility MLP (Model 1) |
| `outfitrec/train.py`, `sweep.py` | training with early stopping; hyper-parameter grid + seeds |
| `outfitrec/personalize.py` | user style profiles, preference scores, Model 2 score combination |
| `outfitrec/metrics.py` | per-user AUC / NDCG@10 (vectorized), bootstrap CIs, paired tests |
| `outfitrec/evaluate.py` | the experiment: protocols, alpha tuning, ablations, FITB, completion |
| `outfitrec/recommend.py` | exhaustive top-3 outfit generation for a query item (proposal Step 4) |
| `outfitrec/figures.py`, `examples.py` | report figures; qualitative examples |
| `outfitrec/images.py` | item images via a minimal remote (HTTP range request) LMDB reader |

## Data and code we did not write (attribution)

- **Polyvore-U dataset**: Lu, Hu, Jiang, Chen, Zeng. *Learning Binary Code for Personalized
  Fashion Recommendation*, CVPR 2019. We use the 630-user split (`tuples_630`).
- **Processed dataset files and ResNet-34 features**:
  [`lzcn/outfit-datasets`](https://huggingface.co/datasets/lzcn/outfit-datasets) on Hugging Face
  (processing scripts at [github.com/lzcn/outfit-datasets](https://github.com/lzcn/outfit-datasets)).
  We use their tuple files and LMDB features as-is. Features come from an ImageNet-pretrained
  torchvision ResNet-34.
- **Evaluation protocol**: per-user AUC and NDCG averaged over users, as in Lu et al. (2019) and
  [`lzcn/outfit-recommendation`](https://github.com/lzcn/outfit-recommendation)
  (`datasets/metrics/user_metric.py`). We reimplemented the metrics ourselves; no code was copied.
- **Resampled random-mix negatives** (`--resample-negatives`): idea taken from the "randmix"
  negative sampling in `lzcn/outfit-recommendation`; our implementation is our own.
- Libraries: PyTorch, NumPy, pandas, SciPy, scikit-learn, matplotlib, lmdb, huggingface_hub.

Everything in `outfitrec/` was written for this project. Report any AI-assisted code or
writing according to the course policy.
