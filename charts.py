"""Part C — Task 5: Chart-drawing functions returning matplotlib Figures (Agg backend, no file saved)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets):
    """Bar chart of mean closed-ticket resolution hours across the four metro cities."""
    closed = tickets.loc[tickets["resolution_hours"].notna() & tickets["city"].isin(METROS)]
    means = closed.groupby("city")["resolution_hours"].mean().reindex(METROS)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(means.index, means.values, color="#1f77b4")
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Metro City")
    ax.set_ylabel("Mean Resolution Hours")
    ax.set_title(
        f"Hyderabad averages {means['Hyderabad']:.1f}h resolution vs Bengaluru {means['Bengaluru']:.1f}h (4 metros)"
    )
    return fig


def chart_resolution_hist(tickets):
    """Histogram of closed-ticket resolution_hours."""
    vals = tickets["resolution_hours"].dropna()

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(vals, bins=25, color="#2ca02c", edgecolor="white")
    ax.set_xlabel("Resolution Hours")
    ax.set_ylabel("Closed Tickets")
    ax.set_title(
        f"Resolution times skew right: median {vals.median():.1f}h, mean {vals.mean():.1f}h (n={len(vals)})"
    )
    return fig


def chart_corr_heatmap(features):
    """Correlation heatmap of numeric columns in subscriber_features.csv."""
    num_df = features.select_dtypes(include="number").drop(columns=["retention_offer_declined"], errors="ignore")
    corr = num_df.corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    max_churn_r = corr["churned"].drop("churned").abs().max() if "churned" in corr.columns else 0.0
    ax.set_title(
        f"Correlations across {len(num_df.columns)} clean numeric features (max |r| with churn = {max_churn_r:.2f})"
    )
    return fig