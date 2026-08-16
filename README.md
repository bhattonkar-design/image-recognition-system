# 📷 AI Image Recognition System

An interactive deep learning-powered Computer Vision web application built with **Flask**, **TensorFlow / Keras (MobileNetV2)**, and **JavaScript**. The application allows users to upload images and receive instant object classification with top-5 confidence breakdowns and visual probability meters.

Developed as **Project 2 / Task 3** for the **1-Month Python Developer Internship** at **Codec Technologies**.

---

## 🌟 Key Features

- **Deep Learning Inference:** Utilizes pre-trained **MobileNetV2** (ImageNet weights) for fast, accurate object recognition.
- **Top-5 Predictions:** Displays the primary prediction along with a detailed confidence breakdown for alternative classes.
- **Drag-and-Drop Interface:** Responsive modern dark-theme UI with instant image preview.
- **RESTful API Backend:** Clean Flask endpoints (`/api/predict`) handling image ingestion, preprocessing, and inference.

---

## 🛠️ Tech Stack

- **Backend:** Python 3.x, Flask
- **Deep Learning / Vision:** TensorFlow, Keras (MobileNetV2), Pillow, NumPy
- **Frontend:** HTML5, CSS3, JavaScript (Fetch API)

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone [https://github.com/bhattonkar-design/image-recognition-system.git](https://github.com/bhattonkar-design/image-recognition-system.git)
cd image-recognition-system