# Phishing Email Detection using Machine Learning and Deep Learning

This project implements a **phishing detection model**
of **Deep Learning (CNN)** and **Classical Machine
Learning models** to accurately classify phishing emails and other models to compare the performance differnce.

------------------------------------------------------------------------

## Project Overview

The system combines a **Convolutional Neural Network (CNN)** for deep
text pattern recognition with traditional ML classifiers for performance
comparison.\
It provides an **interactive Streamlit UI** that supports single email
and batch file processing, along with **explainable AI (LIME)**
visualizations.

------------------------------------------------------------------------

## Features

-   **Deep Learning (CNN):**\
    Uses a custom Keras-based CNN model with tokenization for textual
    email data.\
    Supports both single email analysis and batch detection.

-   **Classical Machine Learning Models:**\
    Includes Logistic Regression, Random Forest, Neural Network, and
    Support Vector Machine models (Joblib `.pkl` files).\
    Enables comparative testing across multiple classifiers.

-   **Streamlit Interface:**\
    Clean and user-friendly UI for model selection, email input, and
    real-time predictions.

-   **Explainable AI (LIME):**\
    Highlights the most influential words contributing to
    classification.

-   **Batch Processing Support:**\
    Upload `.txt` or `.csv` files for bulk phishing detection.

------------------------------------------------------------------------

## Environment Setup

``` bash

# Install dependencies
pip install numpy pandas scikit-learn tensorflow keras joblib streamlit lime matplotlib
```

------------------------------------------------------------------------

## How to Run

### **CNN Model (Deep Learning)**

``` bash
streamlit run main.py
```

### **Hybrid Models (ML)**

``` bash
streamlit run main.py
```

Both apps provide: - Input methods: Paste, `.txt`, or `.csv` upload\
- Real-time phishing probability and explanations

------------------------------------------------------------------------

## Evaluation Metrics

Each model was tested on labeled datasets using: - **Accuracy** -
**Precision** - **Recall** - **F1-Score**

The CNN model provided the most consistent performance on large text
samples, while traditional ML models offered interpretability and faster
inference for small-scale tasks.

------------------------------------------------------------------------

## Summary

This project delivers an **end-to-end phishing detection system** that
blends explainable deep learning with traditional ML techniques.\
It aims to support cybersecurity teams in **identifying and explaining
phishing attempts** efficiently and transparently.
