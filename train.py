import os
import zipfile
import json
import argparse
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
from config import IMG_SIZE, BATCH_SIZE, EPOCHS, MODEL_PATH, MODEL_DIR, CLASSES_PATH, CM_PATH
from model_definition import build_model

def extract_dataset(zip_path, extract_path):
    if not os.path.exists(extract_path):
        print("Extracting dataset...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_path)
        print("Extraction complete!")
    return extract_path

def train(dataset_dir):
    print(f"Loading dataset from: {dataset_dir}")
    
    # Auto-detect if user passed parent folder
    folders = [f for f in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, f))]
    if len(folders) == 1:
        dataset_dir = os.path.join(dataset_dir, folders[0])
        print(f"Auto-navigating to inner dataset folder: {dataset_dir}")
        
    train_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_dir,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_dir,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE
    )

    class_names = train_ds.class_names
    print(f"\nDetected Cancer Types: {class_names}")
    
    # Save class names for inference
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(CLASSES_PATH, 'w') as f:
        json.dump(class_names, f)

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    # Build model dynamically based on number of classes found
    model = build_model(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3), num_classes=len(class_names))
    
    print("\nTraining starting...")
    history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)

    # Save the model
    model.save(MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

    # Evaluate and save plots
    print("Generating evaluation metrics...")
    y_true, y_pred = [], []
    for images, labels in val_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(preds, axis=1))
        
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix: Statistical Accuracy')
    plt.savefig(CM_PATH)
    
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))
    print("\nTraining complete! You can now run the Streamlit app: `streamlit run app.py`")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Lung Cancer Detection Model')
    parser.add_argument('--dataset_dir', type=str, required=True, help='Path to extracted dataset directory')
    args = parser.parse_args()
    
    train(args.dataset_dir)
