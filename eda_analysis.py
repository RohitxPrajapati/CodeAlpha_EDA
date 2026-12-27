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
    cleaned = df.drop_duplicates().copy()
    cleaned["Title"] = cleaned["Title"].fillna("")
    cleaned["Review Text"] = cleaned["Review Text"].fillna("")
    for col in ["Division Name", "Department Name", "Class Name"]:
        cleaned[col] = cleaned[col].fillna("Unknown")
    cleaned["Review_Length"] = cleaned["Review Text"].str.len()
    cleaned["Word_Count"] = cleaned["Review Text"].str.split().str.len()
    cleaned["Age_Group"] = pd.cut(
        cleaned["Age"],
        bins=[17, 25, 35, 45, 55, 65, 105],
        labels=["18-25", "26-35", "36-45", "46-55", "56-65", "66+"],
    )
    cleaned.to_csv("data/cleaned_reviews.csv", index=False)
    print("Saved cleaned dataset to data/cleaned_reviews.csv")
    return cleaned


def detect_outliers_iqr(df: pd.DataFrame, columns: list) -> None:
    print("\nIQR Outlier Summary:")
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
    sns.countplot(data=df, x="Rating", palette="viridis", ax=axes[0])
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
    clean = clean_data(raw)
    detect_outliers_iqr(clean, ["Age", "Positive Feedback Count", "Review_Length"])
    run_hypothesis_tests(clean)
    save_plots(clean)
