# LungInsight AI: Lung Cancer Detection System

This is a complete, explainable AI solution for classifying lung cancer from CT scans, featuring a custom Convolutional Neural Network (CNN), Grad-CAM visual explanations, and a beautiful Streamlit Graphical User Interface.

## Project Structure
- `app.py`: The Streamlit web application.
- `train.py`: Script to process the dataset, train the model, and evaluate it.
- `model_definition.py`: Defines the CNN architecture using the Keras Functional API.
- `gradcam.py`: Logic for generating and overlaying Gradient-weighted Class Activation Maps.
- `config.py`: Shared configurations and paths.
- `requirements.txt`: Python package dependencies.

## Setup Instructions

1. **Install Dependencies:**
   Ensure you have Python installed, then run:
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the Model (If not already trained):**
   You need a dataset containing subfolders for each cancer type (e.g., `adenocarcinoma`, `large.cell.carcinoma`, `normal`, `squamous.cell.carcinoma`).
   Run the training script, pointing it to your dataset directory:
   ```bash
   python train.py --dataset_dir "C:\Path\To\Your\Extracted\Dataset"
   ```
   *(Wait for training to complete. It will save the model and generate a confusion matrix.)*

3. **Launch the Dashboard:**
   Start the interactive web interface:
   ```bash
   streamlit run app.py
   ```

## Features
- **Upload & Analyze:** Upload any CT scan to receive an instant prediction.
- **Explainable AI:** View the Grad-CAM heatmap to see exactly *where* the AI found signs of malignancy.
- **Analytics:** View the confusion matrix and probability distribution of the AI's confidence.
