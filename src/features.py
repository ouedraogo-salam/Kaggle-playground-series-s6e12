"""Feature engineering and model-ready matrices."""
import pandas as pd


def add_features(d: pd.DataFrame) -> pd.DataFrame:
    """Domain features: stress/well-being composites, career ratios, AI-related interaction."""
    d = d.copy()
    eps = 1e-6
    d["stress_gap"] = d["burnout_score"] - d["engagement_score"]
    d["wellbeing_mean"] = d[["engagement_score", "manager_support_score",
                             "work_life_balance_score"]].mean(axis=1)
    d["burnout_x_overtime"] = d["burnout_score"] * d["overtime_hours_per_week"]
    d["overtime_per_wlb"] = d["overtime_hours_per_week"] / (d["work_life_balance_score"] + eps)
    d["eng_x_support"] = d["engagement_score"] * d["manager_support_score"]
    d["income_per_level"] = d["monthly_income"] / d["job_level"].clip(lower=1)
    d["tenure_ratio"] = d["years_at_company"] / (d["total_working_years"] + 1)
    d["promo_gap_ratio"] = d["years_since_promotion"] / (d["years_at_company"] + 1)
    d["years_per_company"] = d["total_working_years"] / (d["num_prior_companies"] + 1)
    d["hike_x_perf"] = d["salary_hike_pct"] * d["performance_rating"]
    d["perf_minus_review"] = d["performance_rating"] - d["last_review_score"]
    d["ai_risk_x_use"] = d["perceived_ai_job_risk"] * d["uses_ai_tools_at_work"].astype(int)
    return d


def build_matrices(train: pd.DataFrame, test: pd.DataFrame, feat_cols: list):
    """Return (X_train, X_test, num_cols, cat_cols) with consistent 'category' dtypes."""
    tr, te = add_features(train[feat_cols]), add_features(test[feat_cols])
    num_cols = tr.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = [c for c in tr.columns if c not in num_cols]
    for c in cat_cols:
        tr[c] = tr[c].astype("category")
        te[c] = pd.Categorical(te[c], categories=tr[c].cat.categories)
    return tr, te[tr.columns], num_cols, cat_cols
