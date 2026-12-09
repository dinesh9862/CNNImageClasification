import pandas as pd

from src.config import RESULT_DIR

def save_results(results):

    df = pd.DataFrame(results)

    output_file = RESULT_DIR / "cnn_experiment_results.csv"

    df.to_csv(output_file, index=False)

    print("\n Experiment results saved to: ")

    print(output_file)

    print("\n Result Summary: ")
    print(df.to_string(index=False))

    return df