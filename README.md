# Customized CNN for Chest X-Ray Classification
DL3 Lab Assignment 1. Custom model trained from scratch with TensorFlow/Keras on a balanced limited subset of the Chest X-Ray Pneumonia dataset. Normal = 0, Pneumonia = 1. See metrics.json, model_summary.txt, training_curves.png and confusion_matrix.png for measured results. Academic use only; not a medical diagnostic tool. Do not upload private patient images.

Dataset: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

The Static version recreates the identical CNN in TensorFlow.js and imports its trained weights. Image resizing in the browser can produce minor differences from Pillow.
