import torch

from src.config import (
    DEVICE,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    CHECKPOINT_DIR
)

from src.dataset.cifar10_data import get_dataloaders

from src.experments.run_experiments import run_single_experiment, run_all_experiments

from src.engine.evaluator import evaluate_model
from src.utils.results import save_results
from src.utils.plotter import plot_experiment_results


def main():

    print("=" * 55)
    print("CNN IMAGE CLASSIFICATION - CIFAR-10")
    print("=" * 55)

    print("Device: ", DEVICE)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    print("Learning Rate:", LEARNING_RATE)
    print("Batch Size:", BATCH_SIZE)
    print("Epochs:", EPOCHS)

     # Load dataset
    train_loader, val_loader, test_loader = (
        get_dataloaders(BATCH_SIZE)
    )

    # Run baseline experiment
    baseline_result = run_single_experiment(
        experiment_name="Baseline CNN",
        parameter_value="2 layers, 3x3, Max Pooling",
        train_loader=train_loader,
        val_loader=val_loader,
        num_layers=2,
        kernel_size=3,
        pooling="max",
        epochs=EPOCHS
    )

    # Save baseline model
    # Recreate and train a separate model if you want to
    # save it here; the experiment runner returns metrics only.

    results = [baseline_result]
    # results = run_all_experiments

    # Save results
    df = save_results(results)

    # Generate graphs
    plot_experiment_results(df)

    print("\nBaseline experiment completed!")


if __name__ == "__main__":
    main()