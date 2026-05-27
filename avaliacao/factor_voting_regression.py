
import os
import argparse
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LassoCV, RidgeCV
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import KFold


def main():
    parser = argparse.ArgumentParser(description="Factor analysis via OLS, LassoCV, RidgeCV, and a voting heuristic.")
    parser.add_argument("--input", required=False,default="avaliacao/data.csv" ,help="Path to CSV file.")
    parser.add_argument("--output-dir", required=False,default="avaliacao/outputs" ,help="Directory to save outputs.")
    parser.add_argument("--response", default="validation_f1", help="Response column.")
    parser.add_argument("--factors", nargs="+", default=["learning_rate", "epochs","eval_batch_size"], help="Factor columns.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    df = pd.read_csv(args.input)
    factors = args.factors
    response = args.response

    missing = [c for c in factors + [response] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    coded = pd.DataFrame(index=df.index)
    level_maps = {}
    for col in factors:
        levels = sorted(df[col].dropna().unique())
        if len(levels) != 2:
            raise ValueError(f"Factor '{col}' must have exactly 2 levels. Found: {levels}")
        level_maps[col] = {levels[0]: -1.0, levels[1]: 1.0}
        coded[col] = df[col].map(level_maps[col]).astype(float)

    # Main effects + interactions
    X_df = coded.copy()
    for a, b in combinations(factors, 2):
        X_df[f"{a}:{b}"] = coded[a] * coded[b]
    if len(factors) == 3:
        X_df[f"{factors[0]}:{factors[1]}:{factors[2]}"] = coded[factors[0]] * coded[factors[1]] * coded[factors[2]]

    X = X_df.values
    y = df[response].values

    cv = KFold(n_splits=4, shuffle=True, random_state=0)
    models = {
        "OLS": LinearRegression(),
        "LassoCV": LassoCV(alphas=np.logspace(-5, 0, 500), cv=cv, random_state=0, max_iter=200000),
        "RidgeCV": RidgeCV(alphas=np.logspace(-5, 5, 500), cv=cv),
    }

    coef_rows = []
    fit_rows = []
    factor_score_rows = []

    for name, model in models.items():
        model.fit(X, y)
        pred = model.predict(X)
        rmse = float(np.sqrt(mean_squared_error(y, pred)))
        fit_rows.append(
            {
                "model": name,
                "alpha": float(model.alpha_) if hasattr(model, "alpha_") else np.nan,
                "intercept": float(model.intercept_),
                "r2_train": float(r2_score(y, pred)),
                "rmse_train": rmse,
            }
        )

        coef = pd.Series(model.coef_, index=X_df.columns)
        for term, val in coef.items():
            coef_rows.append(
                {
                    "model": name,
                    "term": term,
                    "coefficient": float(val),
                    "abs_coefficient": float(abs(val)),
                }
            )

        # Aggregate importance by factor:
        # main effect gets full weight; interaction effect is split equally
        # among factors involved in the interaction.
        scores = {f: 0.0 for f in factors}
        for term, val in coef.items():
            parts = term.split(":")
            share = abs(val) / len(parts)
            for p in parts:
                scores[p] += share
        for factor, score in scores.items():
            factor_score_rows.append(
                {
                    "model": name,
                    "factor": factor,
                    "aggregated_importance": float(score),
                }
            )

    coef_df = pd.DataFrame(coef_rows).sort_values(["model", "abs_coefficient"], ascending=[True, False])
    fit_df = pd.DataFrame(fit_rows)
    factor_score_df = pd.DataFrame(factor_score_rows)

    # Voting heuristic: Borda-like points
    score_pivot = factor_score_df.pivot(index="model", columns="factor", values="aggregated_importance")[factors]
    ranks = score_pivot.rank(axis=1, method="average", ascending=False)
    points = 4 - ranks

    vote_rows = []
    selected = list(points.sum(axis=0).sort_values(ascending=False).index[:2])
    for factor in factors:
        vote_rows.append(
            {
                "factor": factor,
                "total_points": float(points[factor].sum()),
                "mean_rank": float(ranks[factor].mean()),
                "selected_for_refinement": "yes" if factor in selected else "no",
            }
        )
    vote_df = pd.DataFrame(vote_rows).sort_values(["total_points", "mean_rank"], ascending=[False, True])

    main_effect_rows = []
    for factor in factors:
        agg = df.groupby(factor)[response].agg(["mean", "std", "count"]).reset_index()
        for _, row in agg.iterrows():
            main_effect_rows.append(
                {
                    "factor": factor,
                    "level": row[factor],
                    "mean_response": row["mean"],
                    "std": row["std"],
                    "count": row["count"],
                }
            )
    main_means_df = pd.DataFrame(main_effect_rows)
    combo_df = df.groupby(factors)[response].agg(["mean", "std", "count"]).reset_index().sort_values("mean", ascending=False)
    best = combo_df.iloc[0].to_dict()

    coef_df.to_csv(os.path.join(args.output_dir, "model_coefficients.csv"), index=False)
    fit_df.to_csv(os.path.join(args.output_dir, "model_fit_summary.csv"), index=False)
    factor_score_df.to_csv(os.path.join(args.output_dir, "factor_importance_by_model.csv"), index=False)
    vote_df.to_csv(os.path.join(args.output_dir, "voting_summary.csv"), index=False)
    main_means_df.to_csv(os.path.join(args.output_dir, "main_effect_means.csv"), index=False)
    combo_df.to_csv(os.path.join(args.output_dir, "combination_means.csv"), index=False)

    summary = f"""
Factor analysis using OLS, LassoCV, RidgeCV, and a voting heuristic
Input file: {os.path.basename(args.input)}
Response: {response}

Factors: {', '.join(factors)}
Observed levels:
""" + "\n".join([f"- {f}: {sorted(df[f].unique())}" for f in factors]) + f"""

Coding:
- each factor was coded as -1 / +1
- models include main effects + interactions

Voting summary:
{vote_df.to_string(index=False)}

Recommended factors for refinement:
- {", ".join(vote_df.query("selected_for_refinement == 'yes'")["factor"].tolist())}

Best observed combination:
""" + "\n".join([f"- {f}: {best[f]}" for f in factors]) + f"""
- mean_{response}: {best['mean']:.6f}
"""
    with open(os.path.join(args.output_dir, "analysis_summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary.strip() + "\n")

    print(summary.strip())


if __name__ == "__main__":
    main()
