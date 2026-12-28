# What makes a board game highly rated?

This project predicts the average BoardGameGeek rating of 20,322 games from their year, complexity, play time, mechanics and other details.

**Result:** without the site's own ranking, the best model explains about 56% of the variation in ratings on held-out games. With the ranking it explains 94%, but that number is misleading, because BoardGameGeek calculates the ranking from the ratings.

| Model | R², without BGG rank | R², with BGG rank |
|---|---|---|
| Linear regression | 0.359 | 0.621 |
| Ridge regression | 0.358 | 0.621 |
| Random forest | 0.555 | 0.866 |
| **Gradient boosting** | **0.556** | 0.941 |

All scores are on the same 20% test set. Use the first column to judge the models.

## What matters most

Without the ranking, the year of publication and the complexity of the game are the strongest signals.

![Feature importance without BGG rank](figures/feature_importance_without_rank.png)

## How it works

- **Features:** year, player counts, play time, minimum age, complexity, number of ratings, the 20 most common mechanics and the 8 game domains.
- **Tuning:** grid search with 5-fold cross-validation for the random forest and gradient boosting.
- **Two rounds:** every model is fitted with and without the ranking, to show how much the ranking gives away.

## Limits

- The number of ratings is known only after a game is released, so this is not yet a tool to score a new design.
- Cross-validation without shuffling gives lower scores, about 0.43 for gradient boosting without the ranking. The file is ordered, so the result depends on how the data is split.
- The last comparison chart in the notebook repeats the scores with the ranking. The table above uses the test-set score that each model printed.

## Run it

Open `BGG_Data_Analysis.ipynb` in Jupyter or Colab, and set the file path to `bgg_dataset_1.cleaned.full.csv`, which is in this repository.

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```
