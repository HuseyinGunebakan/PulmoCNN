# Customized CNN for Chest X-Ray Classification
DL3 Lab Assignment 1. Custom model trained from scratch with TensorFlow/Keras on a balanced limited subset of the Chest X-Ray Pneumonia dataset. Normal = 0, Pneumonia = 1. See metrics.json, model_summary.txt, training_curves.png and confusion_matrix.png for measured results. Academic use only; not a medical diagnostic tool. Do not upload private patient images.

Dataset: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

The Static version recreates the identical CNN in TensorFlow.js and imports its trained weights. Image resizing in the browser can produce minor differences from Pillow.

## v1.2 — Input validation
A separate custom CNN screens grayscale chest X-rays versus unrelated images before the original disease CNN runs. Negative data: Bundled scikit-image sample photographs and non-chest images; disjoint original files across splits; training crops only, scikit-learn bundled handwritten digits, disjoint sample indices, Synthetic blank/noise/gradient/shapes. Train, validation and test subsets are separate; threshold selected on validation only. The original 400-image pneumonia experiment and its metrics remain unchanged. See `guard_metrics.json` for actual input-guard test results. Color and low-contrast inputs are also rejected. The guard is experimental and may accept some unrelated or non-chest medical images or reject valid X-rays. Not for clinical use.
