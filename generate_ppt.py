import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN

prs = Presentation()

# Slide 1: Title Slide (with 5 placeholders for Name/Reg)
title_slide_layout = prs.slide_layouts[0]
slide = prs.slides.add_slide(title_slide_layout)
title = slide.shapes.title
subtitle = slide.placeholders[1]

title.text = "LungInsight AI\nPrecision Lung Cancer Detection"
subtitle.text = (
    "Name: _______________________\n"
    "Registration Number: _______________________\n"
    "Course/Section: _______________________\n"
    "Date: _______________________\n"
    "Institution: _______________________"
)

# Slide 2: Problem Statement
bullet_slide_layout = prs.slide_layouts[1]
slide2 = prs.slides.add_slide(bullet_slide_layout)
shapes = slide2.shapes
shapes.title.text = "Introduction & Problem Statement"
body_shape = shapes.placeholders[1]
tf = body_shape.text_frame
tf.text = "Lung cancer is one of the leading causes of cancer-related mortality globally."
p = tf.add_paragraph()
p.text = "Early detection dramatically improves patient prognosis."
p = tf.add_paragraph()
p.text = "Manual radiological review of CT scans is time-consuming and subjective."
p = tf.add_paragraph()
p.text = "Goal: Develop an AI assistant to rapidly and transparently analyze CT scans."

# Slide 3: Dataset
slide3 = prs.slides.add_slide(bullet_slide_layout)
shapes = slide3.shapes
shapes.title.text = "Dataset & Methodology"
tf = shapes.placeholders[1].text_frame
tf.text = "The AI was trained on a verified Kaggle dataset containing 4 classes:"
p = tf.add_paragraph()
p.text = "1. Adenocarcinoma"
p.level = 1
p = tf.add_paragraph()
p.text = "2. Large Cell Carcinoma"
p.level = 1
p = tf.add_paragraph()
p.text = "3. Squamous Cell Carcinoma"
p.level = 1
p = tf.add_paragraph()
p.text = "4. Normal (Healthy Lungs)"
p.level = 1
p = tf.add_paragraph()
p.text = "Images were preprocessed, normalized to [0, 1], and resized to 256x256."

# Slide 4: CNN Architecture
slide4 = prs.slides.add_slide(bullet_slide_layout)
shapes = slide4.shapes
shapes.title.text = "System Architecture (CNN)"
tf = shapes.placeholders[1].text_frame
tf.text = "Built using TensorFlow/Keras Functional API:"
p = tf.add_paragraph()
p.text = "Block 1: Conv2D (32 filters) + MaxPool (Low-level features)"
p = tf.add_paragraph()
p.text = "Block 2: Conv2D (64 filters) + MaxPool (Mid-level textures)"
p = tf.add_paragraph()
p.text = "Block 3: Conv2D (128 filters) + MaxPool (High-level spatial targeting)"
p = tf.add_paragraph()
p.text = "Dense Head: 128 Neurons + 50% Dropout to prevent overfitting"
p = tf.add_paragraph()
p.text = "Output: Softmax activation for 4-class probability distribution"

# Slide 5: Grad-CAM
slide5 = prs.slides.add_slide(bullet_slide_layout)
shapes = slide5.shapes
shapes.title.text = "Explainable AI (Grad-CAM)"
tf = shapes.placeholders[1].text_frame
tf.text = "Addressing the AI 'Black-Box' problem:"
p = tf.add_paragraph()
p.text = "Grad-CAM (Gradient-weighted Class Activation Mapping) provides visual explanations."
p = tf.add_paragraph()
p.text = "Extracts gradients from the final convolutional layer (Block 3)."
p = tf.add_paragraph()
p.text = "Generates a spatial heatmap highlighting the exact tissues the AI used for diagnosis."
p = tf.add_paragraph()
p.text = "Fosters clinical trust by showing doctors exactly WHERE the AI is looking."

# Slide 6: Features
slide6 = prs.slides.add_slide(bullet_slide_layout)
shapes = slide6.shapes
shapes.title.text = "Interface & Medical Validation"
tf = shapes.placeholders[1].text_frame
tf.text = "Interactive Glassmorphism Dashboard built with Streamlit."
p = tf.add_paragraph()
p.text = "Medical Validation Shield: Mathematically blocks color photographs (HSV saturation check)."
p = tf.add_paragraph()
p.text = "Side-by-Side Mode: Allows simultaneous comparison of multiple patient scans."
p = tf.add_paragraph()
p.text = "Medical AI Copilot: Integrated Groq LLM to assist users live during exhibitions."

# Slide 7: Conclusion
slide7 = prs.slides.add_slide(bullet_slide_layout)
shapes = slide7.shapes
shapes.title.text = "Conclusion"
tf = shapes.placeholders[1].text_frame
tf.text = "LungInsight AI proves that deep learning can be both highly accurate and transparent."
p = tf.add_paragraph()
p.text = "Provides a scalable, instant diagnostic assistant for radiologists."
p = tf.add_paragraph()
p.text = "The integration of XAI (Grad-CAM) ensures medical accountability."
p = tf.add_paragraph()
p.text = "Future Scope: Integration into hospital PACS systems and real-time clinical trials."

prs.save("LungInsight_Exhibition_Presentation.pptx")
print("PowerPoint presentation generated successfully!")
