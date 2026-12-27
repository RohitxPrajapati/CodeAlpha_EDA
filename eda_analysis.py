from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

DATA_PATH = Path("data/Womens Clothing E-Commerce Reviews.csv")
Path("data").mkdir(exist_ok=True)
Path("visuals").mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")


def load_and_inspect(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    print("Shape:", df.shape)
    print("\nData Types:\n", df.dtypes)
    print("\nMissing Values:\n", df.isna().sum())
    print("\nDuplicate Rows:", df.duplicated().sum())
    print("\nSummary:\n", df.describe(include="all").T[["count", "mean", "std", "min", "max"]])
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates().copy()
    df["Title"] = df["Title"].fillna("")
    df["Review Text"] = df["Review Text"].fillna("")
    for col in ["Division Name", "Department Name", "Class Name"]:
        df[col] = df[col].fillna("Unknown")
    df["Review_Length"] = df["Review Text"].str.len()
    df["Word_Count"] = df["Review Text"].str.split().str.len()
    df.to_csv("data/cleaned_reviews.csv", index=False)
    return df


def summarize_distributions_and_categories(df: pd.DataFrame) -> None:
    print("\nRating Distribution:")
    rating_counts = df["Rating"].value_counts().sort_index()
    rating_pct = (rating_counts / len(df) * 100).round(2)
    print(pd.DataFrame({"Count": rating_counts, "Percentage (%)": rating_pct}))

    print("\nRecommendation Distribution:")
    rec_counts = df["Recommended IND"].value_counts().sort_index()
    rec_pct = (rec_counts / len(df) * 100).round(2)
    print(pd.DataFrame({"Count": rec_counts, "Percentage (%)": rec_pct}))

    for col in ["Division Name", "Department Name", "Class Name"]:
        grouped = (
            df[df[col] != "Unknown"]
            .groupby(col)["Recommended IND"]
            .agg(Count="count", Recommendation_Rate=lambda s: round(s.mean() * 100, 2))
            .sort_values("Recommendation_Rate", ascending=False)
        )
        print(f"\nRecommendation Rate by {col} (%):\n{grouped}")


def detect_outliers_iqr(df: pd.DataFrame, columns: list) -> None:
    print("\nIQR Outlier Detection:")
    for col in columns:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = ((df[col] < low) | (df[col] > high)).sum()
        print(f"{col}: bounds=[{low:.2f}, {high:.2f}], outliers={count}")


def run_hypothesis_tests(df: pd.DataFrame) -> None:
    print("\nHypothesis Testing (alpha=0.05):")
    rec = df[df["Recommended IND"] == 1]
    not_rec = df[df["Recommended IND"] == 0]
    for col in ["Age", "Review_Length"]:
        t_stat, p_val = stats.ttest_ind(rec[col], not_rec[col], equal_var=False)
        print(f"Welch t-test ({col}): t={t_stat:.3f}, p={p_val:.4e}")
    filtered = df[df["Division Name"] != "Unknown"]
    ct = pd.crosstab(filtered["Division Name"], filtered["Recommended IND"])
    chi2, p_chi, dof, _ = stats.chi2_contingency(ct)
    print(f"Chi-square (Division vs Recommended): chi2={chi2:.3f}, dof={dof}, p={p_chi:.4e}")
    for col in ["Age", "Review_Length", "Positive Feedback Count"]:
        rho, p_val = stats.spearmanr(df["Rating"], df[col])
        print(f"Spearman (Rating vs {col}): rho={rho:.3f}, p={p_val:.4e}")


def save_plots(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.countplot(data=df, x="Rating", hue="Rating", palette="viridis", legend=False, ax=axes[0])
    axes[0].set_title("Rating Distribution")
    sns.histplot(data=df, x="Age", bins=30, kde=True, color="steelblue", ax=axes[1])
    axes[1].set_title("Customer Age Distribution")
    plt.tight_layout()
    plt.savefig("visuals/eda_distributions.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    cols = ["Age", "Rating", "Recommended IND", "Positive Feedback Count", "Review_Length", "Word_Count"]
    sns.heatmap(df[cols].corr(method="spearman"), annot=True, cmap="coolwarm", fmt=".2f", vmin=-1, vmax=1)
    plt.title("Spearman Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("visuals/eda_correlation.png", dpi=200)
    plt.close()
    print("Saved EDA plots to visuals/")


if __name__ == "__main__":
    raw = load_and_inspect(DATA_PATH)
    cleaned = clean_data(raw)
    summarize_distributions_and_categories(cleaned)
    detect_outliers_iqr(cleaned, ["Age", "Positive Feedback Count", "Review_Length"])
    run_hypothesis_tests(cleaned)
    save_plots(cleaned)
