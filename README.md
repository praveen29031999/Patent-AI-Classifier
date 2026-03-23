# Patent-AI-Classifier
An AI tool that classifies patent claims into Biotechnology or Information Technology using TF-IDF and LinearSVC.
# 🛡️ Patent-AI-Classifier (Bio vs. Tech)

A high-accuracy Machine Learning system designed to categorize complex patent claims into **Biotechnology** or **Information Technology**.

### 🚀 The Problem
Patent claims often share overlapping legal language (e.g., "method," "system," "data"), making them difficult for simple keyword-search tools to classify accurately.

### 💡 The Solution
This project utilizes a **Linear Support Vector Machine (LinearSVC)** combined with **TF-IDF Vectorization**. By focusing on the relative importance of words rather than just frequency, the model achieved **100% accuracy** on a balanced test set of 80 patent samples.

### 🛠️ Tech Stack
* **Language:** Python 3.x
* **NLP:** `TfidfVectorizer` (with English stop-word filtering)
* **ML Model:** `LinearSVC` (Support Vector Machine)
* **Metrics:** `classification_report` (Scikit-Learn)

### 📊 Performance
* **Accuracy:** 1.00
* **Precision/Recall (Bio):** 1.00
* **Precision/Recall (Tech):** 1.00
