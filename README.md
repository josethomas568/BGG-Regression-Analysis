# Board Game Rating Prediction Engine

A robust machine learning pipeline designed to predict the average community rating of tabletop games using the BoardGameGeek dataset. 

Gradient-boosted trees explain about **56% of the variance in ratings (cross-validated $R^2$ = 0.562)** from game attributes and the number of raters. With BGG Rank added, $R^2$ rises to 0.94, but that result is not a fair test: BGG computes the rank from the ratings, so it leaks the target. Both results are shown below.

## The Business Problem
When designing and publishing new tabletop games, creators need to understand exactly what attributes—mechanics, complexity, playtime, and themes—resonate most with the gaming community. 

Traditional linear models fail to capture the complex, compounding interactions between various game mechanics. They struggle to accurately map how nuanced characteristics (e.g., how "Area Majority" combined with high "Complexity") influence the final community rating.

## Feature Engineering Strategy
To force the model to learn the true value of specific game traits, the architecture was designed to process a rich set of 39 engineered features. 

By scaling numerical distributions and one-hot encoding categorical variables, the gradient-boosted trees dedicated 100% of their computational power to evaluating how specific mechanics, domains (e.g., Strategy Games, Party Games), complexity weights, and user engagement metrics drive the final community rating. 

## Model Performance
Trained on 20,322 games from BoardGameGeek. Each score is the mean $R^2$ over the same five shuffled folds. Run `python evaluate.py` to reproduce the table.

| Model | Without BGG Rank (use this) | With BGG Rank (leaks the target) |
| :--- | :--- | :--- |
| Linear Regression | 0.375 | 0.622 |
| Ridge Regression | 0.375 | 0.622 |
| Random Forest | 0.557 | 0.869 |
| **Gradient Boosting** | **0.562** | 0.943 |

The notebook reports lower scores for most models because its folds are not shuffled and the average rating rises through the file. Its Ridge score uses a shuffled split, so do not compare it with the others there. On equal folds, Ridge and plain linear regression score the same. The final comparison in the notebook has old output: it shows the scores with BGG Rank, although its title says "Without BGG RANK".

---

## Tech Stack & Architecture
* Data Engineering & EDA: `pandas`, `numpy`, `seaborn`, `matplotlib`
* Machine Learning: `scikit-learn` (HistGradientBoosting, RandomForest, Ridge, Lasso)
* Data Processing: `StandardScaler`, `SimpleImputer`

---

Developed by Jose Thomas as a demonstration of end-to-end data science, exploratory data analysis, and advanced predictive modeling.
