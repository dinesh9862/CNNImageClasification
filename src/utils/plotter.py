
import matplotlib.pyplot as plt

from src.config import PLOT_DIR


def plot_experiment_results(df):

    experiments = df["Experiment"].unique()

    for experiment in experiments:

        experiment_df = df[
            df["Experiment"] == experiment
        ].copy()

        plt.figure(figsize=(8, 5))

        plt.bar(
            experiment_df["Parameter"],
            experiment_df["Validation Accuracy"]
        )

        plt.xlabel("Parameter Value")

        plt.ylabel("Validation Accuracy (%)")

        plt.title(
            f"Effect of {experiment} on CNN Accuracy"
        )

        plt.tight_layout()

        filename = (
            experiment.lower().replace(" ", "_")
            + "_comparison.png"
        )

        plt.savefig(PLOT_DIR / filename)

        plt.close()

    print("\nExperiment graphs saved to:", PLOT_DIR)
