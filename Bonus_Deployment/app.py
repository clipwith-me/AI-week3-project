"""
Bonus Task: MNIST Digit Classifier Web Application
===================================================

A Streamlit web interface for the MNIST handwritten digit classifier.
Users can draw digits and get real-time predictions from the CNN model.

Features:
- Interactive canvas for drawing digits
- Real-time predictions with confidence scores
- Model performance metrics display
- Sample predictions gallery

To run:
    streamlit run app.py

Author: AI Tools Assignment Team
"""

import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image, ImageOps
import cv2
import matplotlib.pyplot as plt
from streamlit_drawable_canvas import st_canvas

# Page configuration
st.set_page_config(
    page_title="MNIST Digit Classifier",
    page_icon="🔢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        background-color: #f5f5f5;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        background-color: white;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================================
# Load Model
# ============================================================================

@st.cache_resource
def load_model():
    """Load the pre-trained MNIST model"""
    try:
        # Try to load saved model
        model = keras.models.load_model('../Part2_Practical/Task2_Deep_Learning/mnist_cnn_model.h5')
        return model, True
    except:
        # If model doesn't exist, create and train a simple one
        st.warning("Pre-trained model not found. Loading MNIST dataset and training a new model...")

        # Load data
        (X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()
        X_train = X_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
        X_test = X_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0

        # Build simple model
        model = keras.Sequential([
            keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Conv2D(64, (3, 3), activation='relu'),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Flatten(),
            keras.layers.Dense(64, activation='relu'),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(10, activation='softmax')
        ])

        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        # Train briefly
        with st.spinner('Training model... This will take a moment.'):
            model.fit(X_train, y_train, epochs=3, batch_size=128, verbose=0)

        return model, False

# ============================================================================
# Preprocessing Functions
# ============================================================================

def preprocess_canvas_image(image_data):
    """
    Preprocess the canvas image for model prediction

    Args:
        image_data: numpy array from canvas

    Returns:
        preprocessed image ready for model
    """
    # Convert to grayscale if needed
    if len(image_data.shape) == 3:
        image_data = cv2.cvtColor(image_data, cv2.COLOR_RGB2GRAY)

    # Invert colors (canvas is white on black, MNIST is black on white)
    image_data = 255 - image_data

    # Resize to 28x28
    image_data = cv2.resize(image_data, (28, 28), interpolation=cv2.INTER_AREA)

    # Normalize
    image_data = image_data.astype('float32') / 255.0

    # Reshape for model
    image_data = image_data.reshape(1, 28, 28, 1)

    return image_data

# ============================================================================
# Main App
# ============================================================================

def main():
    # Title
    st.title("🔢 MNIST Handwritten Digit Classifier")
    st.markdown("### AI Tools Assignment - Bonus Deployment Task")
    st.markdown("---")

    # Sidebar
    with st.sidebar:
        st.header("About")
        st.info("""
        This application uses a Convolutional Neural Network (CNN)
        to classify handwritten digits (0-9).

        **How to use:**
        1. Draw a digit on the canvas
        2. Click 'Predict' to see the result
        3. Check the confidence scores
        """)

        st.header("Model Information")
        model, is_pretrained = load_model()

        if is_pretrained:
            st.success("✓ Pre-trained model loaded")
        else:
            st.warning("⚠ Using newly trained model")

        # Model architecture
        with st.expander("Model Architecture"):
            st.text(f"Total Parameters: {model.count_params():,}")
            st.text(f"Layers: {len(model.layers)}")

        st.header("Settings")
        stroke_width = st.slider("Brush Size", 10, 30, 20)
        canvas_size = st.slider("Canvas Size", 200, 400, 280)

    # Main content
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Draw a Digit")

        # Create canvas
        canvas_result = st_canvas(
            fill_color="rgba(255, 255, 255, 0)",
            stroke_width=stroke_width,
            stroke_color="#FFFFFF",
            background_color="#000000",
            height=canvas_size,
            width=canvas_size,
            drawing_mode="freedraw",
            key="canvas",
        )

        # Buttons
        col_a, col_b = st.columns(2)
        with col_a:
            predict_button = st.button("🎯 Predict", type="primary")
        with col_b:
            clear_button = st.button("🗑️ Clear Canvas")

    with col2:
        st.subheader("Prediction Results")

        if canvas_result.image_data is not None and predict_button:
            # Preprocess image
            input_image = preprocess_canvas_image(canvas_result.image_data)

            # Make prediction
            with st.spinner('Analyzing...'):
                predictions = model.predict(input_image, verbose=0)
                predicted_digit = np.argmax(predictions[0])
                confidence = predictions[0][predicted_digit]

            # Display results
            st.markdown(f"""
            <div class="prediction-box">
                <h1 style="text-align: center; color: #4CAF50; font-size: 72px;">
                    {predicted_digit}
                </h1>
                <h3 style="text-align: center;">
                    Confidence: {confidence*100:.2f}%
                </h3>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("---")

            # Show preprocessed image
            st.markdown("**Preprocessed Image (28x28):**")
            fig, ax = plt.subplots(figsize=(3, 3))
            ax.imshow(input_image.reshape(28, 28), cmap='gray')
            ax.axis('off')
            st.pyplot(fig)
            plt.close()

            # Confidence scores for all digits
            st.markdown("**Confidence Scores:**")

            # Create bar chart
            fig, ax = plt.subplots(figsize=(10, 4))
            digits = range(10)
            bars = ax.bar(digits, predictions[0] * 100, color='skyblue', alpha=0.7)
            bars[predicted_digit].set_color('#4CAF50')
            ax.set_xlabel('Digit', fontsize=12)
            ax.set_ylabel('Confidence (%)', fontsize=12)
            ax.set_title('Prediction Confidence for Each Digit', fontsize=14)
            ax.set_xticks(digits)
            ax.grid(axis='y', alpha=0.3)
            st.pyplot(fig)
            plt.close()

            # Top 3 predictions
            st.markdown("**Top 3 Predictions:**")
            top3_indices = np.argsort(predictions[0])[::-1][:3]

            for i, idx in enumerate(top3_indices, 1):
                emoji = "🥇" if i == 1 else "🥈" if i == 2 else "🥉"
                st.write(f"{emoji} **{i}.** Digit **{idx}** - {predictions[0][idx]*100:.2f}%")

        else:
            st.info("👆 Draw a digit on the canvas and click 'Predict'")

    # Additional section: Sample predictions
    st.markdown("---")
    st.subheader("📊 Sample Predictions from Test Set")

    if st.button("Generate Random Samples"):
        # Load test data
        (_, _), (X_test, y_test) = keras.datasets.mnist.load_data()
        X_test_processed = X_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0

        # Get random samples
        sample_indices = np.random.choice(len(X_test), 5, replace=False)

        cols = st.columns(5)
        for i, idx in enumerate(sample_indices):
            with cols[i]:
                # Predict
                pred = model.predict(X_test_processed[idx:idx+1], verbose=0)
                pred_digit = np.argmax(pred[0])
                confidence = pred[0][pred_digit]
                true_digit = y_test[idx]

                # Display
                fig, ax = plt.subplots(figsize=(2, 2))
                ax.imshow(X_test[idx], cmap='gray')
                ax.axis('off')

                if pred_digit == true_digit:
                    color = 'green'
                    status = '✓'
                else:
                    color = 'red'
                    status = '✗'

                ax.set_title(
                    f'{status}\nTrue: {true_digit}\nPred: {pred_digit}\n{confidence*100:.0f}%',
                    fontsize=10,
                    color=color
                )
                st.pyplot(fig)
                plt.close()

    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666;">
        <p>Built with Streamlit & TensorFlow | AI Tools Assignment 2025</p>
        <p>Model Architecture: CNN (Convolutional Neural Network)</p>
    </div>
    """, unsafe_allow_html=True)

# ============================================================================
# Run App
# ============================================================================

if __name__ == "__main__":
    main()
