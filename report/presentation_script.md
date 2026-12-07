# Presentation Script: Does Knowing Your Style Help?

ECE 460J Final Project · video presentation · Avery Neale, Illango Zaruba, Sivan Syed

> **DRAFT.** This is a starting script. Say it in your own words, swap parts if you like, and
> follow the course policy on AI assistance. Every number here matches `report/report.md`.

## Run sheet

| # | Time | Speaker | On screen |
|---|---|---|---|
| 1 | 0:00–0:55 | Avery | Slide 1: title |
| 2 | 0:55–2:00 | Avery | Slide 2: two questions |
| 3 | 2:00–3:15 | Avery | Slide 3: data |
| 4 | 3:15–4:25 | Illango | Slide 4: baseline + Model 1 |
| 5 | 4:25–5:35 | Illango | Slide 5: **Figure 1**, training curves |
| 6 | 5:35–6:50 | Illango | Slide 6: Model 2 style vector |
| 7 | 6:50–8:10 | Sivan | Slide 7: the three test protocols |
| 8 | 8:10–9:40 | Sivan | Slide 8: **Figure 2**, main results |
| 9* | 9:40–10:45 | Sivan | Slide 9: three sources of randomness |
| 10 | 10:45–12:10 | Sivan | Slides 10–11: **Figures 3–4**, alpha and history |
| 11* | 12:10–13:25 | Avery | Slide 12: **Figure 5**, completion |
| 12 | 13:25–14:20 | Avery | Slide 13: **Figure 6**, per-user analysis |
| 13 | 14:20–16:20 | Illango | Slides 14–15: **Figures 7–8**, two users |
| 14* | 16:20–17:20 | Illango | Slide 16: course concepts |
| 15 | 17:20–18:20 | Sivan | Slide 17: limitations + next steps |
| 16 | 18:20–18:45 | Avery | Slide 18: answer + credits |

**Estimated length: about 18:45** (2,258 spoken words at 140 words per minute, plus a few seconds per slide change and pointing cue). Speaking time: Avery ≈ 5:55 · Illango ≈ 6:35 · Sivan ≈ 6:15. Sections marked * are optional; dropping all of them saves about 3:25.

**Slides:** https://claude.ai/artifact/2QXfX4aEU4PZDS7ggHdk2D (18 slides; each slide’s speaker notes
hold its lines from this script). The slide numbers below match that deck.

*[Lines in brackets are stage directions, not spoken.]*

---

## Script

### 1. Opening and the question (0:00–0:55, Avery)

> **SHOW** Slide 1: title "Does Knowing Your Style Help? Personalized Outfit Recommendation",
> the three names, ECE 460J.

**AVERY:** Hi, I'm Avery, and together with Illango and Sivan, this is our ECE 460J final
project on personalized outfit recommendation. Here's the problem. Say you own a black top
and want to know what to wear with it. Plenty of bottoms and shoes would technically work.
But which of those would *you* actually wear? That depends on you, not just on the clothes.
So our research question is: does using a person's previous outfits improve
recommendations, compared to clothing compatibility alone? Spoiler: yes, but in a more
specific way than we expected. Over the next few minutes we'll walk through our data, our
three models, how we tested them, and what we found.

### 2. Why personalization (0:55–2:00, Avery)

> **SHOW** Slide 2: left side, two boxes: "Do the pieces go together? → compatibility
> (about the clothes)" and "Is it *you*? → taste (about the person)". Right side, a
> diagram: "1 item you own + 5 outfits you like → 3 complete outfits".

**AVERY:** Picking an outfit really mixes two questions. *[point to the first box]* First,
do the pieces go together? That's compatibility, and it's mostly about the clothes.
*[point to the second box]* Second, is it something you'd wear? That's taste, and it's
about the person. Most outfit recommenders only answer the first question: they learn which
tops, bottoms and shoes look good together. But two people can look at the same set of good
outfits and pick completely different ones. *[point to the diagram]* So we built a system
that takes one item you own, plus five outfits you like, and returns three complete outfits
that match the item and your style. Then we measured whether those five outfits actually
help. We compared three models: a simple similarity baseline, a neural network that only
knows compatibility, and that same network plus a personal style vector.

### 3. Data (2:00–3:15, Avery)

> **SHOW** Slide 3: "Polyvore-U, 630 users". Table: about 201 / 20 / 36 outfits per user
> (train / validation / test); 10 random-mix negatives per real outfit; 212k items with
> ResNet-34 features. One example outfit (top, bottom, shoes) on the right.

**AVERY:** Our data is Polyvore-U, from Lu and colleagues at CVPR 2019. Polyvore was a
fashion website where people built and shared outfits, and we used the version with 630
users. Every outfit is exactly three items: a top, a bottom and shoes. Each user has about
200 training outfits, 20 validation outfits and 36 test outfits, which adds up to about 127
thousand training outfits and 23 thousand test outfits. For every real outfit, the dataset
also gives ten negative examples, which are just random mixes of a top, a bottom and shoes.
One nice detail: a user's test outfits never reuse items from their own training outfits,
so a model can't just memorize that this person owns this skirt. We didn't train an image
model ourselves. We used 512-number ResNet-34 features that the lzcn outfit-datasets
project extracted for all 212 thousand items, from a network pretrained on ImageNet. So
this is transfer learning: the CNN describes each item, and everything we train sits on
top of that.

### 4. Baseline and Model 1 (3:15–4:25, Illango)

> **SHOW** Slide 4: top half, "Baseline: average cosine similarity of the 3 items'
> features". Bottom half, a diagram: [top 512 | bottom 512 | shoes 512] → 512 → 256 →
> P(real outfit). Caption: "BCE loss · Adam · 1.4 M training examples".

**ILLANGO:** Thanks, Avery. I'm Illango, and I'll cover the models. Our baseline comes
straight from our proposal: score an outfit by how similar its three items look, using the
average cosine similarity of their features. The idea is that items that look alike go
together. As you'll see, that mostly doesn't hold: a white blouse and a navy skirt look
nothing alike, but they make a fine outfit. *[point to the diagram]* Model 1 is a
feed-forward neural network. We concatenate the top, bottom and shoe features into one
1,536-number vector and pass it through two fully connected layers of 512 and 256 units,
with ReLU and dropout. The output is one number: the probability that this is a real outfit
rather than a random mix. We trained it with binary cross-entropy and Adam on 1.4 million
examples: every real training outfit plus its ten random negatives.

### 5. Overfitting and how we fixed it (4:25–5:35, Illango)

> **SHOW** Slide 5 · Figure 1: `training_curves.png`
>
> ![thumb](../results/figures/training_curves.png)

**ILLANGO:** Our first version overfit almost immediately. *[point to the solid blue line,
left panel]* This is validation loss with no dropout. It bottoms out at epoch 3 and then
climbs, while training loss, the dashed line, keeps falling. The network was memorizing:
each real outfit came with the same ten negatives every epoch, so it could learn them by
heart. Two fixes helped. The first was dropout. We'd planned to compare 0 and 0.2, and we
added 0.5 after seeing this. The second was drawing a fresh set of random negatives every
epoch, an idea we took from the lzcn outfit-recommendation code. *[point to the solid green
line, right panel]* With dropout 0.5 and fresh negatives, validation loss keeps improving
until epoch 24. To choose the settings, we trained 18 configurations, combining three
network widths, three dropout rates and two kinds of negatives, and compared them on
validation loss only. The final Model 1 gets a per-user test AUC of 0.78 against random
mixes.

### 6. Model 2: adding the user's style (5:35–6:50, Illango)

> **SHOW** Slide 6: diagram: 5 liked outfits → average → *style vector*; candidate outfit
> → cosine similarity → *style score*. Formula below:
> score = (1 − α) · compatibility + α · style, with α = 0.45 chosen on validation.

**ILLANGO:** Model 2 adds the user. We take five outfits from the user's training history,
standing in for the five outfits they like. Each outfit is described by its three items'
image features, centered and normalized, and we average the five into one style vector.
Any candidate outfit then gets a style score: its cosine similarity to that vector.
*[point to the formula]* The final score mixes the two signals: one minus alpha times
compatibility, plus alpha times style, after putting both on the same scale. Alpha equal to
zero is just Model 1; alpha equal to one is style only. We chose alpha on the validation
set, and it came out at 0.45. Two details matter. Profiles only ever use training outfits,
so nothing leaks from the test set. And there's no per-user training, so this works for a
brand-new user the moment they pick five outfits. Now Sivan will explain how we tested it.

### 7. How we tested it (6:50–8:10, Sivan)

> **SHOW** Slide 7: table with three rows. **random**: your outfits vs. random mixes →
> measures compatibility. **other**: your outfits vs. other users' real outfits → measures
> taste only. **mixed**: both → the realistic case. Footer: "per-user AUC · 630 users ·
> 95% bootstrap CIs · control: someone else's profile".

**SIVAN:** Thanks, Illango. I'm Sivan, and I'll cover the evaluation and results. The most
important decision in our project turned out to be *how* we tested. The standard test on
this dataset ranks each user's real outfits against the random mixes. But a random mix is a
bad outfit for everyone, so that test mostly measures compatibility. So we added a harder test. *[point to the "other" row]* We rank
each user's real outfits against real outfits created by *other* users. Every candidate
there is a good outfit, so the only way to win is to know whose style it is. We also report
a mixed version with both kinds of negatives. That's the realistic case, and we tuned alpha on it. Our main metric is per-user AUC: the probability that one of your real
outfits is ranked above a negative, where 0.5 is a coin flip. We compute it for each of the
630 users, average, and put 95% bootstrap confidence intervals over users. Finally, as a
control, we rerun Model 2 with each user's profile swapped for a random other user's.

### 8. Main result (8:10–9:40, Sivan)

> **SHOW** Slide 8 · Figure 2: `main_results.png`. Zoom in on the left (AUC) panel if you can.
>
> ![thumb](../results/figures/main_results.png)

**SIVAN:** Here's the main result. *[point to the gray squares]* The cosine baseline is
barely above chance, so looking alike really isn't the same as going together. *[point to
the blue dot, left group]* Model 1 does well against random mixes: 0.78. *[point to the
blue dot, middle group]* But against other people's real outfits it's at 0.50, exactly a
coin flip. That's the key finding: compatibility alone has no idea which good outfits are
yours. *[point to the orange dot, middle group]* Adding just five liked outfits raises that
to 0.60. That's an improvement of 0.10, with a 95% confidence interval from 0.096 to 0.107,
and 94% of users improve. *[point to the right group]* In the mixed setting it goes from
0.64 to 0.69, and against random mixes Model 2 loses nothing. *[point to the hollow
circles]* And here's the control. Give each user someone else's five outfits, and the gain
disappears, right back to chance. So the improvement really comes from that person's own
taste. *[point to the right panel]* NDCG at 10, which only looks at the top of each list,
tells the same story: in the mixed setting Model 2 roughly doubles it, from 0.08 to 0.16.

### 9. Are these results reliable? (9:40–10:45, Sivan, optional)

> **SHOW** Slide 9: "Three sources of randomness". Rows: **which users** → bootstrap 95% CI
> ≈ ±0.005 · **training seed** (5 seeds) → SD of the gain 0.0016 · **which 5 outfits**
> (5 random profiles) → SD ≈ 0.001. Footer: "paired Wilcoxon test: p far below 0.001".

**SIVAN:** Before trusting a 0.10 improvement, we should ask how much it could move by
chance. There are three sources of randomness. *[point to the first row]* First, which
users we happened to test on. That's what the bootstrap intervals measure, and they're about
plus or minus 0.005. *[point to the second row]* Second, the random seed used to train
Model 1. We retrained it five times, re-tuning alpha each time, and the improvement against
other users' outfits stayed at 0.10, with a standard deviation of 0.0016. *[point to the
third row]* Third, which five outfits we pick for a user's profile. We drew five different
random profiles per user, and the average AUC moved by only about 0.001. All three are tiny
compared with the effect. We also ran a paired Wilcoxon signed-rank test on the per-user
differences, and the p-value is far below 0.001.

### 10. How much style, and how much history (10:45–12:10, Sivan)

> **SHOW** Slide 10 · Figure 3: `alpha_curves.png`
>
> ![thumb](../results/figures/alpha_curves.png)

**SIVAN:** How much should style count? *[point to the left panel]* As alpha goes up, the
orange line, other users' outfits, keeps rising. The blue line, random mixes, eventually
falls, because with too much style the model starts accepting random outfits that just
happen to look like you. The green mixed line peaks around 0.45 on both validation, dotted,
and test, solid, so our tuning didn't overfit. *[point to the right panel]* If we build the
style vector from Model 1's hidden layer instead of the raw image features, it barely helps.
That layer was trained to tell real outfits from random ones, and it seems to throw away
what makes one person's taste different from another's.

> **SHOW** Slide 11 · Figure 4: `k_sweep.png`
>
> ![thumb](../results/figures/k_sweep.png)

**SIVAN:** *[switch slides]* And more history helps. *[point along the green line]* Even
one liked outfit adds 0.02 AUC in the mixed setting, five outfits add 0.05, and fifty add
about 0.10. After that the returns flatten out; with all 200 training outfits the gain is
0.105. Avery will now look at the results in more detail.

### 11. Item-level tasks (12:10–13:25, Avery, optional)

> **SHOW** Slide 12 · Figure 5: `completion.png`
>
> ![thumb](../results/figures/completion.png)

**AVERY:** Ranking whole outfits is one test. We also checked two item-level tasks that are
closer to how someone would use the app. The first: take one of the user's real outfits,
keep one item, and ask the model to find the true pair of other two items among 100
candidate pairs. *[point to the left group]* When the 99 wrong pairs are random items, both
models get the true pair into the top three about 20% of the time, against 3% for chance.
Personalization adds nothing there, because it's a compatibility question. *[point to the
right group]* But when the wrong pairs come from other people's real outfits, Model 2 gets
the true pair into the top three 10.9% of the time, against 8.2% for Model 1. That's about
a third more hits. The second task is the dataset's fill-in-the-blank test: pick the missing
item out of four. Both models score about 49% there, and personalization makes no
difference, again because the wrong answers are random items.

### 12. Who benefits (13:25–14:20, Avery)

> **SHOW** Slide 13 · Figure 6: `user_analysis.png`
>
> ![thumb](../results/figures/user_analysis.png)

**AVERY:** Averages hide a lot, so we looked at individual users. *[point to the left
histogram]* Against other users' outfits, 94% of users improve. In the mixed setting, 83%
improve, but 17% get worse. *[point to the scatter plot]* To explain that, we measured how
consistent each user's style is, meaning how similar their training outfits are to each
other. Users with a consistent style gain the most; the Spearman correlation is 0.43. In the
most consistent quarter of users, only 10% get worse. In the least consistent quarter, 28%
do. That makes sense: if you wear several different styles, the average of five outfits
lands somewhere in between and matches none of them well.

### 13. Two users up close (14:20–16:20, Illango)

> **SHOW** Slide 14 · Figure 7: `examples_ranking_u374.png`
>
> ![thumb](../results/figures/examples_ranking_u374.png)

**ILLANGO:** Let's look at two real users. We picked them mechanically: the user
personalization helped most, and the user it hurt most. *[point to the five liked outfits]*
User 374 likes casual outfits: leather and utility jackets, denim, sneakers and boots. Their
37 real test outfits are hidden among 777 candidates. *[point to the title line]* With
Model 1, the median rank of their real outfits is 344, because it doesn't know who it's
ranking for. With Model 2 it moves up to 88. *[point to "Model 2: top 3"]* The top three
still aren't theirs, but they're other people's outfits in a similar casual style. So five
outfits move you up a lot, but rarely all the way to the top.

> **SHOW** Slide 15 · Figure 8: `recommend_u218_o0_top.png`
>
> ![thumb](../results/figures/recommend_u218_o0_top.png)

**ILLANGO:** *[switch slides]* Now the full recommender. Given one item, we score every
possible bottom-and-shoe combination in the test catalogue, about 180 million outfits. That
takes around 20 seconds, because the network's first layer splits into a separate part for
each item, so each item's part is computed only once. This is user 218, the user
personalization hurt most. *[point to the five liked outfits]* Every liked outfit is a dark
top with slim black jeans. *[point to the palm-print top]* Given this green palm-print top, Model 1
suggests summery options. *[point to "Model 2: top 3"]* Model 2 does exactly what the
profile says: three pairs of jeans. But what the user actually wore *[point to "their real
outfit"]* was yellow print shorts and nude heels, nothing like their history. A single
style vector can't predict someone stepping outside their usual look.

### 14. Connection to the course (16:20–17:20, Illango, optional)

> **SHOW** Slide 18: "What we used from ECE 460J": transfer learning · logistic / BCE loss ·
> train vs. validation curves, early stopping, dropout, augmentation · validation-set tuning ·
> cosine similarity / nearest neighbours · ROC-AUC, NDCG, bootstrap · recommender cold start.

**ILLANGO:** Quickly, how this connects to the course. The image features are transfer
learning: a pretrained CNN used as a fixed feature extractor. Model 1 is a neural
classifier trained with the logistic, or binary cross-entropy, loss. The overfitting story
used the tools we learned for exactly that: train-versus-validation curves, early stopping,
dropout, and a kind of data augmentation with fresh negatives. Every setting, from the
network size to alpha, was chosen on a validation set and never on the test set. The style
score is cosine similarity, close to a nearest-neighbour method. The evaluation uses ROC-AUC,
a ranking metric, and the bootstrap for confidence intervals. And the whole setup is a
recommender-system cold-start problem: a new user with only five outfits, handled with a
content-based profile instead of collaborative filtering.

### 15. Limitations and future work (17:20–18:20, Sivan)

> **SHOW** Slide 17: two columns. **Limitations**: frozen ImageNet features · no gain on
> fill-in-the-blank · one average can't capture several styles · "liked" = created ·
> one dataset. **Next**: learn the style space · mixture of styles · CLIP features ·
> second dataset · small app.

**SIVAN:** Some honest limitations. Our compatibility model uses frozen ImageNet features,
and it's weaker than the end-to-end models in the literature. Personalization doesn't help
pure compatibility questions, and it made rankings worse for about one user in six, mostly
people with varied styles. And in this dataset, "outfits you like" are really outfits users
created. With more time, our next step would be to learn the style space directly,
training it to separate a user's outfits from other users' outfits, since our results show
the choice of space matters a lot. We'd also try a mixture of styles per user, so people
with several looks get several style vectors, stronger image features like CLIP,
and a second dataset.

### 16. Answer and credits (18:20–18:45, Avery)

> **SHOW** Slide 18: "Yes, for the part compatibility can't solve: choosing among outfits
> that all work." Credits: Polyvore-U (Lu et al., CVPR 2019) · features and processed data:
> lzcn/outfit-datasets · per-user evaluation protocol: Lu et al. / lzcn/outfit-recommendation
> · code: github.com/TimillaZ/datascienceproject

**AVERY:** So, does knowing your style help? Yes, for the part of the problem compatibility
can't solve: choosing among outfits that all work. Our data and image features come from Lu
and colleagues and the lzcn outfit-datasets project, and our evaluation follows their
per-user protocol. Our code is linked on the slide. Thanks for watching!

---

## Recording checklist

- **Slides:** the 18-slide deck linked at the top, in the order above. Present it full screen,
  and use its speaker notes as a teleprompter. It can also be downloaded as PowerPoint or PDF.
- **Everyone must speak** (course requirement). Each person has about the same amount of
  time. Swap sections freely.
- **Length:** the full script runs about 18:45. The course instructions say a 15-minute presentation, so if you need to come in at 15:00, drop the optional sections (9, 11 and 14, about 3:25) for roughly 15:20. Then add back whichever optional section you like best.
- **Pointing:** use the mouse cursor or a laser-pointer tool whenever the script says
  *point*. Pause for a beat after each number on Figure 2.
- **Rehearse with a timer** before recording, and adjust using the cut note above.
- **Recording:** one person shares slides in Zoom or Teams and records, and each speaker
  unmutes for their part. Alternatively, each person records their own sections and you
  join the clips.
- **Upload** as an unlisted YouTube video (or submit the file) and add the link to the
  report.
