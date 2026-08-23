import tensorflow as tf
from tensorflow.keras import models, layers

def build_model(input_shape=(256, 256, 3), num_classes=4):
    """
    Builds the Convolutional Neural Network model using the Functional API.
    This allows for explicitly linking layers, which is necessary for Grad-CAM.
    """
    inputs = layers.Input(shape=input_shape)
    
    # Preprocessing: rescale pixel values from [0, 255] to [0, 1]
    x = layers.Rescaling(1./255)(inputs)
    
    # Block 1
    x = layers.Conv2D(32, (3, 3), activation='relu', name="conv_layer_1")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    # Block 2
    x = layers.Conv2D(64, (3, 3), activation='relu', name="conv_layer_2")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    # Block 3 (Target for Grad-CAM)
    x = layers.Conv2D(128, (3, 3), activation='relu', name="target_conv_layer")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    # Classification Head
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    # Build the model
    model = models.Model(inputs=inputs, outputs=outputs)
    
    # Compile the model
    model.compile(
        optimizer='adam', 
        loss='sparse_categorical_crossentropy', 
        metrics=['accuracy']
    )
    
    return model
