import os

# Model hyperparameters
IMG_SIZE = (256, 256)
BATCH_SIZE = 32
EPOCHS = 15

# Default class names (can be overwritten during training if different)
CLASS_NAMES = ['adenocarcinoma', 'large.cell.carcinoma', 'normal', 'squamous.cell.carcinoma']

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "saved_model")
MODEL_PATH = os.path.join(MODEL_DIR, "lung_cancer_cnn.h5")
CLASSES_PATH = os.path.join(MODEL_DIR, "classes.json")
CM_PATH = os.path.join(MODEL_DIR, "confusion_matrix.png")
