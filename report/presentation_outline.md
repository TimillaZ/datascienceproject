# 15-minute presentation outline (draft)

All three members must speak. The split below is only a suggestion; reassign freely.
Figures are in `results/figures/`.

| # | Slide | Time | Speaker | Content / figure |
|---|---|---|---|---|
| 1 | Title + the question | 0:45 | A | "Does knowing your style help?" Show one user's 5 liked outfits next to a query top |
| 2 | Why personalization | 1:00 | A | Compatible ≠ what *you* would wear; research question |
| 3 | Data | 1:30 | A | Polyvore-U 630 users; 201/20/36 outfits per user; random-mix negatives; ResNet-34 features (transfer learning) |
| 4 | Baseline + Model 1 | 1:30 | B | Cosine baseline; MLP on concatenated features, BCE, Adam, early stopping |
| 5 | Overfitting story | 1:30 | B | `training_curves.png`: best epoch 3 without dropout; dropout 0.5 + fresh negatives |
| 6 | Model 2 | 1:15 | B | Style vector = mean of 5 liked outfits; z-scored combination; α tuned on validation |
| 7 | Evaluation design | 1:30 | C | Why random negatives can't answer the question; the "other users" and "mixed" protocols; per-user AUC, bootstrap CIs, shuffled-profile control |
| 8 | Main result | 1:45 | C | `main_results.png`: Model 1 at chance vs. other users; Model 2 +0.10 AUC, 94% of users; control drops to chance |
| 9 | How much style / how many outfits | 1:15 | C | `alpha_curves.png`, `k_sweep.png` |
| 10 | Who benefits | 1:00 | A | `user_analysis.png`: consistent-style users gain most; a minority get worse |
| 11 | Recommendation demo | 1:00 | B | `recommend_u*.png`: Model 1 vs. Model 2 top-3 for the same top |
| 12 | Limitations + future work | 0:45 | C | Frozen features, fixed similarity, FITB unchanged, learned style space |
| 13 | Attribution | 0:15 | any | Dataset, processed features, evaluation protocol, randmix idea |
