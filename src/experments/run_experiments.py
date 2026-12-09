import torch
import torch.nn as nn
import torch.optim as optim

from src.config import DEVICE, LEARNING_RATE, EPOCHS, SEED
from src.model.cnn import CNN
from src.engine.trainer import train_one_epoch
from src.engine.evaluator import evaluate_model
from src.dataset.cifar10_data import get_dataloaders


def run_single_experiment(
    experiment_name,
    parameter_value,
    train_loader,
    val_loader,
    num_layers = 2,
    kernel_size = 3,
    pooling="max",
    epochs=EPOCHS
):
    print("\n" + "=" *50)
    print("Experiment: ", experiment_name)
    print("Parameter value: ", parameter_value)
    print("=" * 50)

    # Ensure comparable, repeatable initial conditions

    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    # Fresh model
    model = CNN(
        num_layers=num_layers,
        kernel_size=kernel_size,
        pooling=pooling
    ).to(DEVICE)

    # Loss Function
    criterion = nn.CrossEntropyLoss()

    # Fresh Optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    final_train_loss = 0.0
    final_val_loss = 0.0
    final_accuracy = 0.0

    for epoch in range(epochs):

        final_train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            DEVICE
        )

        final_val_loss, final_accuracy = evaluate_model(
            model,
            val_loader,
            DEVICE
        )

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Train Loss: {final_train_loss:.4f} "
            f"Val Loss: {final_val_loss:.4f} "
            f"Val Accuracy: {final_accuracy:.2f}%"
        )

    return {
        "Experiment" : experiment_name,
        "Parameter" : str(parameter_value),
        "Epochs" : epochs,
        "Train Loss" : final_train_loss,
        "Validation Loss" : final_val_loss,
        "Validation Accuracy" : final_accuracy
    }


def run_all_experiments():

    results = []

    # Default dataset loaders
    train_loader, val_loader, _ = get_dataloaders(64)

    # ---------------------------------
    # Experiment 1: Kernel Size
    # ---------------------------------

    for kernel in [3, 5, 7]:

        result = run_single_experiment(
            "Kernel Size",
            kernel,
            train_loader,
            val_loader,
            kernel_size=kernel
        )

        results.append(result)

    # ---------------------------------
    # Experiment 2: Convolution Layers
    # ---------------------------------

    for layers in [2, 3]:

        result = run_single_experiment(
            "Convolution Layers",
            layers,
            train_loader,
            val_loader,
            num_layers=layers
        )

        results.append(result)

    # ---------------------------------
    # Experiment 3: Pooling
    # ---------------------------------

    for pooling in ["max", "avg"]:

        result = run_single_experiment(
            "Pooling",
            pooling,
            train_loader,
            val_loader,
            pooling=pooling
        )

        results.append(result)

    # ---------------------------------
    # Experiment 4: Batch Size
    # ---------------------------------

    for bs in [16, 32, 64, 128]:

        train_loader, val_loader, _ = get_dataloaders(bs)

        result = run_single_experiment(
            "Batch Size",
            bs,
            train_loader,
            val_loader
        )

        results.append(result)

    # ---------------------------------
    # Experiment 5: Epochs
    # ---------------------------------

    train_loader, val_loader, _ = get_dataloaders(64)

    for epochs in [5, 10, 15, 20]:

        result = run_single_experiment(
            "Training Epochs",
            epochs,
            train_loader,
            val_loader,
            epochs=epochs
        )

        results.append(result)

    return results
