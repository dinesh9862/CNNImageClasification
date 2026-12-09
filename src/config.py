from pathlib import Path
import torch

#Project Directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"

OUTPUT_DIR = PROJECT_ROOT / "output" / "CIFR10"

CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

PLOT_DIR = OUTPUT_DIR / "plots"

RESULT_DIR = OUTPUT_DIR / "results"


# Create output directories
for directory in [CHECKPOINT_DIR, PLOT_DIR, RESULT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


#Device Configuration
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

#Dataset configuration
NUM_CLASSES = 10
IMAGE_SIZE = 32
INPUT_CHANNELS = 3

TRAIN_SIZE = 45000
VALIDATION_SIZE = 5000

#Training Configuration
BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 5

# Reproducibility

SEED = 42


# CIFR10 classes names
CLASS_NAMES = [
    "Airplane",
    "Automobile",
    "Bird",
    "Cat",
    "Deer",
    "Dog",
    "Frog",
    "Horse",
    "Ship",
    "Truck"
]

print("Device: ", DEVICE)