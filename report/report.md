# Does Knowing Your Style Help? Personalized Outfit Recommendation on Polyvore-U

**ECE 460J Final Project** · Avery Neale, Illango Zaruba, Sivan Syed · Code: `<GitHub link>`

> **DRAFT.** This is a working draft generated alongside the code to record what was built
> and what the experiments measured. The course requires that **all report writing be
> the team's own**, so rewrite every section in your own words before submitting. Follow
> the course policy on AI assistance and disclose it if required. All numbers come from
> `results/` and can be regenerated with the commands in the README.

---

## 1. Introduction and motivation

Choosing what to wear is a two-part decision. The pieces have to *go together* (a
compatibility question that is mostly about the clothes), and they have to be *something
you would actually wear* (a preference question that is about the person). Most outfit
recommenders focus on the first part: they learn which tops, bottoms and shoes look good
together. Two people can disagree completely about which compatible outfit they like,
though.

Our project asks one question:

> **Does incorporating a user's previous outfit preferences improve recommendations
> compared to clothing compatibility alone?**

The scenario we had in mind: a user picks one item they own (say a black top) and shows the
system five outfits they like. The system should then suggest bottoms and shoes that go
with the top **and** match the user's taste.

We built three increasingly informed scorers and compared them on held-out outfits from
630 real Polyvore users:

| | Method | Uses the user? |
|---|---|---|
| Baseline | average pairwise cosine similarity of the items' image features | no |
| Model 1 | a neural network trained to tell real outfits from random item mixes | no |
| Model 2 | Model 1 + similarity to a *style vector* built from 5 outfits the user liked | yes |

**Summary of findings** (details in Section 5):

- A compatibility network (Model 1) is far better than the cosine baseline at rejecting
  random item mixes (per-user AUC 0.781 vs. 0.584). Against *other people's real outfits*,
  though, it is exactly at chance (0.501). Compatibility alone cannot tell *your* outfits
  from anyone else's good outfit.
- Adding a style vector from **just five liked outfits** (Model 2) raises that AUC to
  **0.602 (+0.102, 95% CI [+0.096, +0.107]; 94% of users improve)**. When negatives of
  both kinds are mixed, AUC goes from 0.641 to 0.692 (+0.052 [+0.047, +0.056]). Model 2
  gives up nothing against random mixes.
- The gain is genuinely personal: with a random other user's five outfits, it vanishes.
  It also grows steadily with history, reaching +0.105 in the mixed setting with 200
  outfits. It is largest for users with a consistent style.
- What did not help: building the style vector in the compatibility network's learned
  embedding, and nearest-neighbour instead of averaged profiles. Personalization also
  does not change fill-in-the-blank accuracy, which is a pure compatibility test.

**Answer to the research question:** yes, but only for the part of the problem that
compatibility cannot solve: choosing among outfits that all "work."

## 2. Data

**Polyvore-U** (Lu et al., CVPR 2019) was scraped from Polyvore, a fashion website where
users assembled and shared outfits. We use the 630-user version. Every outfit has exactly
three items (top, bottom, shoes), and every outfit belongs to the user who created it.

| split | outfits per user | total positives | negatives |
|---|---|---|---|
| train | ~201 | 127,326 | 1,273,260 |
| validation | ~20 | 12,565 | 125,650 |
| test | ~36 | 23,054 | 230,540 |

The **negatives** supplied with the dataset are random mixes: for each real outfit, ten
outfits whose top, bottom and shoes were drawn at random from the same split's items. A
user's test outfits never reuse items from that user's training outfits, so a model cannot
memorize "this user owns this skirt."

We did not train an image model. We used the **pre-extracted ResNet-34 features** (512-d,
ImageNet-pretrained, global-average-pooled) that `lzcn/outfit-datasets` provides for all
212,085 items. This is transfer learning: a CNN trained on ImageNet gives a generic
visual description of each item, and everything we train sits on top of it.

## 3. Methods

### 3.1 Baseline: cosine similarity

The proposal's baseline scores an outfit by the average pairwise cosine similarity of
its three items' feature vectors, on the theory that items that look alike go together.
Raw ResNet features are all non-negative (they come after a ReLU), so every pair has high
cosine similarity. We therefore also report a **centered** version that subtracts each
category's mean feature first. The means are computed on training items only.

### 3.2 Model 1: compatibility network

A feed-forward network over the concatenated, standardized features
`[top; bottom; shoes]` (1,536 inputs). It has fully connected ReLU layers with dropout and
one output logit; sigmoid(logit) is the probability that the outfit is real. We trained it
with binary cross-entropy and Adam on all 1.4 M training outfits (real vs. random mix).
Early stopping stops training when validation loss has not improved for 4 epochs and keeps
the best epoch.

**How we picked the hyper-parameters.** Learning rate 1e-3, batch size 1,024 and
patience 4 were our first choices and were not tuned. We then ran a grid of
**18 configurations**, each trained once (seed 0) and compared on validation loss only:

- hidden layers ∈ {[256], [512, 256], [1024, 512]}
- dropout ∈ {0, 0.2, 0.5}
- negatives ∈ {the fixed supplied set, a fresh random-mix set every epoch}

The proposal planned dropout 0 vs. 0.2. We added 0.5 because a 2-epoch test run already
showed a large train/validation gap. The grid was built in two rounds. The first 9 runs
used the fixed negatives and stopped early at epochs 3–11. We then added the second
negative-sampling option: redrawing the negatives every epoch, the "randmix" sampling
used in `lzcn/outfit-recommendation`, so the network practically never sees the same
negative twice. The winning configuration was retrained with 4 more seeds to measure
seed-to-seed variation. In total that is 22 training runs, about 4–6 s per epoch each.

### 3.3 Model 2: adding the user's style

**Style vector.** Following the proposal, we sample **k = 5 outfits from the user's
training history** (the "five outfits they like"). Each outfit `o` is mapped to a unit vector
`φ(o)`, and the user's style vector is the normalized mean of the five. The *preference
score* of a candidate outfit is its cosine similarity to that style vector.
Only training outfits ever enter a profile, so no validation or test outfit leaks into it.

We compared two choices of `φ` on validation data:

- **content**: each item's ResNet feature, centered by its category mean and L2-normalized;
  the three are concatenated. It has no trained parameters and keeps everything the image
  features know about color, pattern and shape.
- **mlp**: Model 1's last hidden layer. This space was trained to separate compatible from
  random outfits.

**Combining.** Compatibility logits and preference scores have different scales, so each
is standardized with the mean and standard deviation from the validation set. Model 2 then
ranks by

    score = (1 − α) · z(compatibility) + α · z(preference)

α = 0 is Model 1 and α = 1 is "style only." We picked α from {0, 0.05, …, 1} and the
representation by **mean per-user AUC on the validation set's mixed protocol**
(Section 4). The test set was not used for any choice.

### 3.4 Generating recommendations (Step 4 of the proposal)

Given one query item, we score **every** possible completion from the test-split item
pool, about 13.5 k bottoms × 13.6 k shoes ≈ 180 million outfits for a top, and return the
three best that do not share an item. Brute force is fast because the network's first
layer is linear and splits over the three items:
`W·[x_top; x_bottom; x_shoe] = W_top·x_top + W_bottom·x_bottom + W_shoe·x_shoe`.
Each item's contribution is computed once, and only the small later layers run per pair.
The content preference score splits the same way. One query takes about 20 s on an RTX
3060 Ti. We checked that the scores match the ordinary (non-decomposed) model to 4 decimals.

## 4. Evaluation design

**Per-user metrics.** As in Lu et al. (2019), every metric is computed **separately for
each user** over that user's candidate outfits and then averaged over the 630 users. We
report ROC-AUC (the chance that a random real outfit outranks a random negative) and
NDCG@10 (how many real outfits land near the top of the list).

**Why one protocol is not enough.** The dataset's negatives are random mixes, so the
standard protocol mostly measures *compatibility*: a random mix is usually a bad outfit for
everyone. It cannot answer our research question. We therefore evaluate three candidate sets
per user:

| protocol | the user's real test outfits are ranked against… | what it measures |
|---|---|---|
| **random** | 10 random item mixes per outfit (the standard protocol) | compatibility |
| **other** | 10 real outfits made by *other* users per outfit | personal taste only; every candidate is a compatible outfit |
| **mix** | both kinds (20 per outfit) | the realistic case; used to tune Model 2 |

**Error bars.** For every mean we resample the 630 users with replacement 10,000 times
and report the 95% percentile interval. For "Model 2 − Model 1" we bootstrap the
**per-user difference** (a paired comparison) and add a Wilcoxon signed-rank test.

**Control.** To check that any gain really comes from *this user's* taste, and not just
from adding another scoring term, we also run Model 2 with each user's profile **replaced
by a random other user's** five outfits (same α).

**Other tasks.** We also report:

- **fill-in-the-blank (FITB)**: the dataset's 23 k questions, where you pick the missing
  item out of 4;
- **conditional completion**: given one item of a real test outfit, rank the true pair of
  remaining items against 99 distractor pairs. The distractors are either random items or
  pairs taken from other users' outfits. We report hit rate @3, because the system shows
  three outfits.

## 5. Results

All numbers below are on the held-out test set unless marked otherwise. The raw values are in
`results/*.csv` and `results/summary.json`.

### 5.1 Training Model 1: overfitting and what fixed it

![training curves](../results/figures/training_curves.png)

*Figure 1. Train (dashed, measured in eval mode on a fixed subset) and validation (solid)
loss for the [512, 256] network. Dots mark the epoch early stopping kept.*

For reference, always predicting the base rate (1 real outfit per 11) gives a BCE of
0.305. The first network we trained, with no dropout and the fixed supplied negatives,
reached its best validation loss (0.271) at **epoch 3**. After that, training loss kept
falling while validation loss climbed (Figure 1, left), a textbook case of overfitting. Each
real outfit appears with the same ten negatives every epoch, so a 0.9 M-parameter network
can simply memorize them.

Two changes helped, and they stack:

*Best validation loss (lower is better), seed 0.*

| [512, 256] network | fixed negatives | fresh negatives every epoch |
|---|---|---|
| dropout 0 | 0.2714 (best epoch 3) | 0.2683 (epoch 3) |
| dropout 0.2 | 0.2692 (epoch 4) | 0.2666 (epoch 8) |
| dropout 0.5 | 0.2642 (epoch 11) | **0.2629 (epoch 24)** |


Across all 18 configurations the trend is similar but not perfectly uniform. Some dropout
(0.2 or 0.5) beat no dropout for every width and negative type (6 of 6), and fresh
negatives beat fixed ones in 8 of 9 matched comparisons. The wider [1024, 512] network
sometimes beat [512, 256] at the same settings, but its best run (0.2651) did not beat the
best [512, 256] run. We kept **[512, 256], dropout 0.5, fresh negatives**.
Retraining it with four more seeds gave validation losses of 0.2626–0.2643 and pooled
validation AUCs of 0.771–0.776, so seed noise is much smaller than the differences in the
table above. Even the best model still shows a train/validation gap (Figure 1, right).
Compatibility from frozen ImageNet features is hard to learn, and the model fits the
training users' outfits better than new ones.

### 5.2 Main result: personalization helps, but only where compatibility cannot

![main results](../results/figures/main_results.png)

*Figure 2. Test-set per-user AUC (left) and NDCG@10 (right), averaged over 630 users.
Whiskers are 95% bootstrap intervals over users; most are smaller than the markers.*

| method | AUC vs. random mixes | AUC vs. other users' outfits | AUC vs. both | NDCG@10 vs. both |
|---|---|---|---|---|
| Baseline: cosine (raw features) | 0.534 [0.527, 0.541] | 0.500 [0.493, 0.507] | 0.517 [0.510, 0.524] | 0.060 |
| Baseline: cosine (centered) | 0.584 [0.579, 0.589] | 0.500 [0.495, 0.505] | 0.542 [0.537, 0.547] | 0.068 |
| **Model 1**: compatibility MLP | 0.781 [0.775, 0.786] | 0.501 [0.493, 0.508] | 0.641 [0.634, 0.647] | 0.080 |
| Style only (α = 1) | 0.649 [0.642, 0.656] | **0.637** [0.631, 0.644] | 0.643 [0.637, 0.650] | **0.194** |
| **Model 2**: MLP + 5-outfit style (α = 0.45) | **0.782** [0.777, 0.787] | 0.602 [0.595, 0.610] | **0.692** [0.686, 0.699] | 0.164 |
| Model 2 with *someone else's* 5 outfits | 0.706 [0.701, 0.710] | 0.498 [0.492, 0.504] | 0.602 [0.596, 0.607] | 0.076 |

**Paired difference, Model 2 − Model 1** (per user; 95% bootstrap CI; Wilcoxon signed-rank):

| protocol | Δ AUC | users improved | Δ NDCG@10 |
|---|---|---|---|
| vs. random mixes | +0.001 [−0.002, +0.005], p = 0.89 | 48% | +0.046 [+0.033, +0.060], p = 2e-9 |
| vs. other users' outfits | **+0.102 [+0.096, +0.107]**, p < 1e-90 | **94%** | +0.090 [+0.081, +0.100] |
| vs. both | **+0.052 [+0.047, +0.056]**, p < 1e-60 | 83% | +0.083 [+0.075, +0.093] |

What this shows:

1. **The cosine baseline barely works.** Items that look alike do not necessarily go
   together. A white sneaker and a white blouse are similar images, but a navy skirt and a
   white blouse are not, and the skirt and blouse still make an outfit. Centering helps a
   little (0.534 → 0.584).
2. **Model 1 learns real compatibility** (0.781 vs. random mixes) **but has zero taste**:
   against other people's real outfits it is exactly at chance (0.501). This is the
   result that motivates personalization. Compatibility alone cannot tell *your* outfits
   apart from anyone else's good outfit.
3. **Adding five liked outfits fixes much of that.** Model 2 lifts AUC against other
   users' outfits from 0.50 to 0.60, and in the realistic mixed setting from 0.641 to
   0.692. 83% of users get better rankings. Against random mixes it gives up nothing
   (+0.001, not significant).
4. **The gain really is personal.** With a random other user's five outfits, Model 2 falls
   to chance against other users' outfits (0.498) and does *worse* than Model 1
   elsewhere (0.706 vs. 0.781). The improvement comes from the user's own taste, not from
   the extra scoring term.
5. **Neither signal is enough alone.** Style alone is the best way to separate a user's
   outfits from other users' (0.637), but it is poor at rejecting random mixes (0.649).
   The combination is the only method that does well on both, which is why it wins the
   mixed protocol.
### 5.3 How much weight to give style (α)

![alpha curves](../results/figures/alpha_curves.png)

*Figure 3. Per-user AUC as the weight on the style score goes from 0 (Model 1) to 1
(style only). Solid lines are test, dotted lines validation.*

- **Validation predicts test well.** The validation (dotted) and test (solid) curves are
  nearly parallel, and the α that is best on validation's mixed protocol (0.45) is also best
  on test. Tuning one scalar on 12.5 k validation outfits did not overfit.
- **Each protocol wants a different α.** Against other users' outfits, more style is
  always better (best at α = 1). Against random mixes, a little style helps: α = 0.25
  reaches 0.800, up from 0.781 at α = 0. Too much style hurts, because random mixes can
  happen to resemble the user's style. The mixed protocol balances the two at 0.45.
- **The ResNet-feature style vector beats the MLP-embedding one** at every α (left vs.
  right panel). With the MLP embedding, style alone reaches only 0.543 against other
  users' outfits, against 0.637 for the raw features. The compatibility network's hidden
  layer has learned to ignore exactly the visual details that separate one person's taste
  from another's.
### 5.4 How many liked outfits are needed (k)

![k sweep](../results/figures/k_sweep.png)

*Figure 4. AUC gain of Model 2 over Model 1 as the profile grows from 1 to 200 training
outfits; α is re-tuned on validation for each k. Bands are 95% bootstrap CIs over users.*

| k | α (validation) | AUC vs. other users | AUC mixed | Δ mixed vs. Model 1 |
|---|---|---|---|---|
| 1 | 0.25 | 0.536 | 0.659 | +0.018 [+0.016, +0.020] |
| 2 | 0.35 | 0.563 | 0.671 | +0.030 [+0.026, +0.033] |
| **5** | **0.45** | **0.602** | **0.692** | **+0.051 [+0.047, +0.056]** |
| 10 | 0.50 | 0.629 | 0.709 | +0.068 [+0.063, +0.074] |
| 20 | 0.55 | 0.652 | 0.723 | +0.083 [+0.077, +0.089] |
| 50 | 0.55 | 0.667 | 0.736 | +0.096 [+0.089, +0.102] |
| 100 | 0.55 | 0.673 | 0.742 | +0.101 [+0.095, +0.108] |
| 200 | 0.60 | 0.685 | 0.746 | +0.105 [+0.098, +0.112] |

- **Even one liked outfit helps** (+0.018 in the mixed setting). The gain roughly triples
  from 1 to 5 outfits (+0.051) and nearly doubles again from 5 to 50 (+0.096). Returns
  diminish after about 50.
- **The more we know about the user, the more weight style earns.** The tuned α rises from
  0.25 to 0.60, because a better style estimate deserves more trust.
- **With enough history, style helps even against random mixes** (+0.03 at k ≥ 50). A
  reliable style vector also tells you which random mixes are implausible for this person.
- **Which five outfits are picked hardly matters on average.** Across five random draws of
  the profile, the user-averaged AUC varies by a standard deviation of only about 0.001.
  The individual-user result can still depend on which outfits were picked.
### 5.5 Which style representation works

Each row is a separate configuration with α re-tuned on validation. The choice was made
by the validation column only.

| outfit vector φ | aggregator | k | α | validation AUC (mixed) | test AUC vs. other users | test AUC mixed |
|---|---|---|---|---|---|---|
| **ResNet features (content)** | **mean** | 5 | 0.45 | **0.684** | **0.602** | **0.692** |
| ResNet features | max (nearest neighbour) | 5 | 0.40 | 0.673 | 0.580 | 0.681 |
| MLP embedding | mean | 5 | 0.25 | 0.642 | 0.513 | 0.646 |
| MLP embedding | max | 5 | 0.20 | 0.641 | 0.510 | 0.645 |
| ResNet features | mean | 20 | 0.55 | 0.713 | 0.652 | 0.723 |
| ResNet features | max | 20 | 0.45 | 0.687 | 0.601 | 0.695 |
| MLP embedding | mean | 20 | 0.40 | 0.644 | 0.519 | 0.649 |
| MLP embedding | max | 20 | 0.25 | 0.643 | 0.515 | 0.647 |

- **Raw image features carry the taste signal; the compatibility embedding does not.**
  The MLP space adds only +0.006 AUC over Model 1 in the mixed setting, compared with +0.051
  for the ResNet features. Its hidden layer was trained to ignore whatever does not predict
  "real vs. random." That plausibly includes cues such as colour palette or formality, which
  are exactly what differ between people. We did not test this directly.
- **Averaging beats nearest-neighbour matching.** We expected the max aggregator to help
  users with several styles. Instead it was worse, and the gap grows with k (0.723 vs. 0.695
  at k = 20). With single outfits as anchors, one oddball liked outfit can pull in many
  wrong candidates. The mean smooths that noise out.

### 5.6 Fill-in-the-blank and "given one item, complete the outfit"

![completion](../results/figures/completion.png)

*Figure 5. Conditional completion: given one item of a real test outfit, is the true pair
of remaining items in the top 3 of 100 candidate pairs? (95% bootstrap CIs over users.)*

| task | Baseline | Model 1 | Model 2 | Model 2 − Model 1 |
|---|---|---|---|---|
| FITB accuracy (1 of 4) | 0.289 | 0.494 [0.486, 0.502] | 0.490 [0.483, 0.497] | −0.003 [−0.009, +0.002], p = 0.24 |
| completion HR@3, random distractors | 0.047 | 0.200 [0.192, 0.207] | 0.198 [0.191, 0.205] | −0.002 [−0.007, +0.003], p = 0.15 |
| completion HR@3, other users' pairs | 0.039 | 0.082 [0.077, 0.086] | **0.109** [0.104, 0.114] | **+0.027 [+0.024, +0.031]**, p < 1e-50 |

The pattern from Section 5.2 shows up again on these item-level tasks. When the wrong
answers are random items (FITB and completion with random distractors), the question is
pure compatibility. Model 2 neither helps nor hurts there; the differences are within noise.
When the wrong answers are pieces other people actually wore together, the question is
partly about taste. In that case Model 2 puts the true pair in its top 3 for **10.9%** of
queries vs. 8.2% for Model 1, a 33% relative improvement. Chance is 3%.
### 5.7 Variation across training seeds

The error bars above come from resampling users. They do not include randomness in
training. We therefore retrained Model 1 with five seeds (same configuration) and re-tuned
α for each. Seed-to-seed spread is tiny compared with the effect:

*Mean ± standard deviation over 5 training seeds; α = 0.45 was selected for every seed.*

| protocol | Model 1 AUC | Model 2 AUC | Δ AUC |
|---|---|---|---|
| vs. random mixes | 0.7805 ± 0.0014 | 0.7810 ± 0.0011 | +0.0005 ± 0.0022 |
| vs. other users | 0.5002 ± 0.0003 | 0.6008 ± 0.0016 | +0.1006 ± 0.0016 |
| mixed | 0.6403 ± 0.0006 | 0.6909 ± 0.0010 | +0.0506 ± 0.0010 |


The third source of randomness, *which* five outfits form a profile, is just as small:
about 0.001 AUC standard deviation over five random draws (Section 5.4).
### 5.8 When personalization helps and when it hurts

![per-user analysis](../results/figures/user_analysis.png)

*Figure 6. Left: per-user AUC change from Model 1 to Model 2. Right: change against
other users' outfits vs. how consistent the user's style is.*

The average gain hides a wide spread (Figure 6, left). Against other users' outfits, 94%
of users improve, with a median of +0.094 and a best of +0.49. In the mixed setting 83%
improve and **17% get worse**, by as much as −0.11.

To explain the spread, we measured each user's **style consistency**: the length of the
mean of all their training-outfit vectors. If every outfit points the same way this is 1;
if they point every which way it is near 0. Observed values range from 0.11 to 0.51. Users with
a consistent style gain the most (Spearman ρ = 0.43 with the mixed-protocol gain, p < 1e-29):

| style consistency quartile | mean consistency | Δ AUC vs. other users | Δ AUC mixed | users made worse (mixed) |
|---|---|---|---|---|
| Q1 (most varied) | 0.15 | +0.064 | +0.020 | 28% |
| Q2 | 0.19 | +0.090 | +0.042 | 18% |
| Q3 | 0.24 | +0.110 | +0.060 | 14% |
| Q4 (most consistent) | 0.35 | +0.143 | +0.084 | 10% |

This is what one would expect of an averaged style vector. For a user who wears several
different styles, the average of five outfits lands somewhere between those styles and
matches none of them well.
### 5.9 Example recommendations

We show three users chosen mechanically, not by hand: the one personalization helped most
(user 374), the median user (456), and the one it hurt most (218), ranked by mixed-protocol
AUC change. Item images come from the dataset's image LMDB (see Section 8). All figures
are in `results/figures/`.

![user 374 ranking](../results/figures/examples_ranking_u374.png)

*Figure 7. User 374 (helped most). Top 3 of their 777 test candidates under each model.
Neither top 3 contains one of their own outfits, but the median rank of their 37 real
outfits improves from 344 to 88.*

User 374's liked outfits are casual: leather and utility jackets, denim, sneakers and
boots. Model 1 has no idea who it is ranking for, so it pushes the user's own outfits to
the middle of the list. With Model 2 their median rank improves by about 250 places. The top 3 is
still filled by other users' outfits that happen to fit this style (black skinny jeans,
sneakers). This shows the limits of a five-outfit profile: it moves the user's outfits up
a lot, but rarely all the way to the top.

![user 218 recommendations](../results/figures/recommend_u218_o0_top.png)

*Figure 8. User 218 (hurt most). Full-catalogue recommendations (about 180 M possible
outfits) for the top of one of their real outfits.*

User 218 shows how personalization fails. All five liked outfits pair a dark top with slim
black or dark jeans. Given a green palm-print top, Model 1 suggests summery combinations
(denim, floral shorts, sandals), while Model 2 does exactly what the profile suggests:
three pairs of jeans with sneakers or loafers. The user actually wore the top with
yellow print shorts and nude heels, an outfit unlike anything in their profile. A static
style vector cannot anticipate a user stepping outside their usual style. One possible
cause is seasonal, but we did not check whether the splits are chronological, so this
is speculation.

One more pattern shows up in these examples. The same pair of blue jeans (bottom #14908)
is Model 1's first choice for all three users' queries. A compatibility model can develop
"hub" items that go with everything. For user 218, Model 2 drops the hub in favour of
items closer to the user's style. We only saw this in a handful of queries and did not
measure it systematically.

## 6. Discussion

### What worked

- **Asking the question with the right negatives.** The most important decision in the
  project was not a model; it was the evaluation. On the dataset's standard protocol,
  personalization looks nearly useless (+0.001 AUC). Only when every candidate is a
  plausible outfit does it become clear that a compatibility model has no idea whose outfit
  is whose, and that five liked outfits recover a large part of that.
- **A simple, training-free style vector.** Averaging five outfits' centered image
  features is crude, but it is cheap, needs no per-user training, and works for a brand-new
  user immediately.
- **Regularizing a model that overfits in 3 epochs.** Dropout and fresh negatives each
  epoch, both standard tools, kept the validation loss falling for 20+ epochs.
- **Careful statistics.** Every choice (architecture, dropout, representation, α, k) was
  made on validation data. Every test number has a bootstrap interval over users. The
  shuffled-profile control rules out the most obvious alternative explanation.

### What did not work / limitations

- **The compatibility model is modest.** A per-user test AUC of 0.78 on frozen ResNet
  features is below the end-to-end CNN models reported on this dataset (Lu et al., 2019).
  `<TODO: quote their exact Polyvore-630 AUC from the paper's results table.>` We never
  fine-tuned the image network.
- **The learned embedding is the wrong space for taste.** The MLP's hidden layer was
  trained only to tell real outfits from random ones. It appears to discard much of what
  distinguishes one person's real outfits from another's (Section 5.5).
- **Personalization does nothing for pure-compatibility questions.** FITB accuracy and
  completion against random distractors did not change (Section 5.6). The style score only
  pays off when the alternatives are themselves plausible outfits.
- **Personalization hurts some users.** About 1 in 6 users ranks worse in the mixed
  setting. This happens more often for users whose outfits are stylistically diverse: 28%
  of the most varied quartile, against 10% of the most consistent. It also happens when a
  user's new outfits break from their history (user 218, Section 5.9). A single mean vector
  cannot represent a user with several distinct styles. The nearest-neighbour aggregator was meant
  to address this, but it was worse at both k = 5 and k = 20 (Section 5.5).
- **"Liked" outfits are really "created" outfits.** Polyvore-U records outfits users
  made, not outfits they liked. We treat a user's past creations as a stand-in for their
  taste.
- **One dataset.** We did not evaluate on Polyvore Outfits or IQON3000, so we do not know
  how well these conclusions transfer.

### Connection to the course

- **Transfer learning / CNN features**: we use ImageNet-pretrained ResNet-34 activations
  as fixed features, exactly the "use a pretrained network as a feature extractor" recipe.
- **Classification with logistic loss**: Model 1 is a neural classifier trained with
  binary cross-entropy (the logistic loss) and Adam.
- **Overfitting and regularization**: train/validation curves, early stopping, dropout,
  and data augmentation in the form of resampled negatives.
- **Hyper-parameter selection on a validation set**: an 18-point grid, plus α and the
  style representation chosen on validation. Test numbers are reported for every
  configuration but were never used to choose one.
- **Similarity and nearest neighbours**: the baseline and the style score are cosine
  similarities; the max aggregator is a 1-nearest-neighbour rule.
- **Evaluation**: ROC-AUC, ranking metrics (NDCG), and the bootstrap for confidence
  intervals, plus a paired non-parametric test.
- **Recommender systems**: the cold-start problem (a new user with only five outfits),
  and a content-based user profile rather than collaborative filtering.

## 7. Future work

- **Learn the style space.** Train a small network `f` so that a user's outfits score
  higher under `cos(f(o), mean f(profile))` than other users' outfits, using other users'
  real outfits as negatives. Section 5.5 shows that the choice of space matters a great deal
  (+0.051 vs. +0.006), so a space trained for taste is the natural next step.
- **Mixture-of-styles profiles** (k-means within a user) for users with diverse taste.
- **Fine-tune the image network** end to end, or use stronger features (e.g. CLIP).
- **Evaluate on a second dataset** (Polyvore Outfits, IQON3000).
- **A small app** (the proposal's stretch goal): pick an item, pick five outfits, get three
  recommendations. `outfitrec/recommend.py` already does the computation in about 20 s.

## 8. Code, data and ideas we did not create

- Polyvore-U dataset: Lu et al., *Learning Binary Code for Personalized Fashion
  Recommendation*, CVPR 2019.
- Processed tuple files and ResNet-34 features: `lzcn/outfit-datasets` (Hugging Face and
  GitHub), used as-is.
- Per-user AUC/NDCG protocol: Lu et al. (2019) and `lzcn/outfit-recommendation`
  (`datasets/metrics/user_metric.py`). We reimplemented it ourselves (vectorized).
- Per-epoch random-mix negative resampling: idea from `lzcn/outfit-recommendation`.
- ImageNet-pretrained ResNet-34 (torchvision), used only through the precomputed features.
- Lu et al. (2026), *Unified Metric Learning for Personalized Fashion Recommendations with
  Fast User Adaptation*; Vasileva et al. (2018), *Learning Type-Aware Embeddings for
  Fashion Compatibility*: related work cited in the proposal.
- Item images in Figures 7–8 are product images from the Polyvore-U dataset (originally
  from Polyvore.com), read from the `lzcn/outfit-datasets` image LMDB.
- The LMDB page format used by our remote image reader (`outfitrec/images.py`) follows the
  LMDB source code (`mdb.c`, Symas/OpenLDAP).
- Libraries: PyTorch, NumPy, pandas, SciPy, scikit-learn, matplotlib, lmdb, huggingface_hub.

All code in `outfitrec/` was written for this project. `<Disclose AI assistance here if
required by the course policy.>`

## 9. References

1. Z. Lu, Y. Hu, Y. Jiang, Y. Chen, B. Zeng. *Learning Binary Code for Personalized Fashion
   Recommendation.* CVPR 2019.
2. Z. Lu et al. *Unified Metric Learning for Personalized Fashion Recommendations with Fast
   User Adaptation.* 2026.
3. M. I. Vasileva et al. *Learning Type-Aware Embeddings for Fashion Compatibility.* ECCV 2018.
4. K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016.
