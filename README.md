# 🎥 Automated Human Behavior Recognition Using CNN + LSTM

<p align="center">
  <strong>Deep Learning | Computer Vision | Video Classification | CNN | LSTM</strong>
</p>

<p align="center">
  A deep learning-based video classification system that recognizes human activities by learning spatial features from video frames and temporal patterns across consecutive frames.
</p>

---

## 🛠️ Tools, Technologies & Techniques

### 💻 Programming Language & Development Environment

<p>
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Google%20Colab-Notebook-F9AB00?logo=googlecolab&logoColor=white" alt="Google Colab"/>
  <img src="https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter&logoColor=white" alt="Jupyter Notebook"/>
</p>

### 🧠 Deep Learning & Computer Vision

<p>
  <img src="https://img.shields.io/badge/TensorFlow-Deep%20Learning-FF6F00?logo=tensorflow&logoColor=white" alt="TensorFlow"/>
  <img src="https://img.shields.io/badge/Keras-Neural%20Networks-D00000?logo=keras&logoColor=white" alt="Keras"/>
  <img src="https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV"/>
</p>

### 📊 Data Processing & Visualization

<p>
  <img src="https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?logo=numpy&logoColor=white" alt="NumPy"/>
  <img src="https://img.shields.io/badge/Pandas-Data%20Processing-150458?logo=pandas&logoColor=white" alt="Pandas"/>
  <img src="https://img.shields.io/badge/Matplotlib-Data%20Visualization-11557C?logo=plotly&logoColor=white" alt="Matplotlib"/>
  <img src="https://img.shields.io/badge/Scikit--learn-ML%20Utilities-F7931E?logo=scikitlearn&logoColor=white" alt="Scikit-learn"/>
</p>

### 🔬 Algorithms & Techniques

<p>
  <img src="https://img.shields.io/badge/CNN-Spatial%20Feature%20Extraction-blueviolet" alt="CNN"/>
  <img src="https://img.shields.io/badge/LSTM-Temporal%20Sequence%20Learning-success" alt="LSTM"/>
  <img src="https://img.shields.io/badge/TimeDistributed-Frame--wise%20CNN-informational" alt="TimeDistributed"/>
  <img src="https://img.shields.io/badge/Max%20Pooling-Spatial%20Downsampling-blue" alt="Max Pooling"/>
  <img src="https://img.shields.io/badge/Dropout-Regularization-orange" alt="Dropout"/>
  <img src="https://img.shields.io/badge/Softmax-Multi--Class%20Classification-green" alt="Softmax"/>
  <img src="https://img.shields.io/badge/Adam-Optimization-red" alt="Adam"/>
  <img src="https://img.shields.io/badge/One--Hot%20Encoding-Label%20Encoding-lightgrey" alt="One Hot Encoding"/>
  <img src="https://img.shields.io/badge/Frame%20Extraction-Video%20Preprocessing-blue" alt="Frame Extraction"/>
</p>

---

## 📌 Project Overview

Human activity recognition is an important computer vision task with applications in video surveillance, sports analytics, healthcare monitoring, smart environments, and human-computer interaction.

This project implements an **Automated Human Behavior Recognition System using a CNN + LSTM architecture** to classify human activities from video sequences.

The system uses **Convolutional Neural Networks (CNNs)** to extract spatial features from individual video frames and **Long Short-Term Memory (LSTM)** networks to learn temporal relationships between consecutive frames.

The model was trained on a selected subset of **18 activity classes from the UCF50 dataset**, using OpenCV for video preprocessing and TensorFlow/Keras for deep learning.

### 🎯 Key Highlights

- Implemented a CNN + LSTM deep learning architecture for video-based human activity recognition.
- Selected and processed **18 activity classes** from the UCF50 dataset.
- Extracted **20 frames per video**, resized to 64 × 64 pixels.
- Processed **2,419 video samples** for model development.
- Used `TimeDistributed` CNN layers for frame-level spatial feature extraction.
- Applied LSTM to capture temporal dependencies across video frames.
- Achieved **95.30% training accuracy** and **82.44% validation accuracy** after 10 epochs.

---

## 🧠 Model Architecture

The proposed architecture combines spatial feature extraction and temporal sequence learning.

| Component | Configuration |
|---|---|
| Input | 20 frames per video |
| Frame resolution | 64 × 64 × 3 |
| CNN | Conv2D (32 filters), Conv2D (64 filters) |
| Pooling | MaxPooling2D |
| Feature extraction | TimeDistributed Flatten |
| Temporal learning | LSTM (64 units) |
| Regularization | Dropout (0.5) |
| Classification | Dense (18 neurons, Softmax) |
| Optimizer | Adam |
| Learning rate | 0.0005 |
| Loss function | Categorical Crossentropy |
| Epochs | 10 |
| Batch size | 4 |

### 🏗️ CNN + LSTM Architecture Diagram

```mermaid
flowchart TD
    A["Input Video"] --> B["Extract 20 Frames"]
    B --> C["Resize Frames to 64 × 64 × 3"]
    C --> D["Normalize Pixel Values"]
    D --> E["Input Sequence<br/>(20, 64, 64, 3)"]

    E --> F["TimeDistributed Conv2D<br/>32 Filters · 3×3 · ReLU"]
    F --> G["TimeDistributed MaxPooling2D"]
    G --> H["TimeDistributed Conv2D<br/>64 Filters · 3×3 · ReLU"]
    H --> I["TimeDistributed MaxPooling2D"]
    I --> J["TimeDistributed Flatten"]
    J --> K["LSTM<br/>64 Units"]
    K --> L["Dropout<br/>0.5"]
    L --> M["Dense Layer<br/>18 Neurons · Softmax"]
    M --> N["Predicted Human Activity"]

    style A fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    style E fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    style K fill:#fef3c7,stroke:#d97706,color:#78350f
    style M fill:#dcfce7,stroke:#16a34a,color:#14532d
    style N fill:#dcfce7,stroke:#16a34a,color:#14532d
```

### 🔍 Understanding the Architecture

**1. Spatial Feature Extraction — CNN**

- `TimeDistributed` applies the same CNN operations independently to each video frame.
- The first convolutional layer extracts low-level visual features.
- The second convolutional layer learns more complex spatial patterns.
- Max pooling reduces spatial dimensions and computational complexity.
- Flatten converts each frame's feature maps into a feature vector.

**2. Temporal Feature Learning — LSTM**

- The LSTM receives the sequence of frame-level feature vectors.
- It learns temporal dependencies and relationships between consecutive frames.
- This allows the model to distinguish activities based on both visual appearance and movement patterns.

**3. Classification — Dense + Softmax**

- Dropout (0.5) helps reduce overfitting during training.
- The final Dense layer contains 18 neurons, corresponding to the 18 activity classes.
- Softmax generates class probabilities.
- The class with the highest predicted probability is selected as the recognized activity.

---

## 🔄 End-to-End Project Workflow

The project follows a complete video-processing and deep learning pipeline.

```mermaid
flowchart TD
    A["UCF50 Dataset"] --> B["Select 18 Activity Classes"]
    B --> C["Explore Video Distribution"]
    C --> D["Read Videos Using OpenCV"]
    D --> E["Extract 20 Frames per Video"]
    E --> F["Resize Frames to 64 × 64"]
    F --> G["Normalize Pixel Values"]
    G --> H["Construct Video Sequences"]
    H --> I["Encode Activity Labels"]
    I --> J["Train-Test Split<br/>80:20"]
    J --> K["Build CNN + LSTM Model"]
    K --> L["Compile Model<br/>Adam + Categorical Crossentropy"]
    L --> M["Train for 10 Epochs"]
    M --> N["Evaluate Model"]
    N --> O["Visualize Accuracy and Loss"]
    O --> P["Predict Activities on Sample Videos"]

    style A fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    style K fill:#fef3c7,stroke:#d97706,color:#78350f
    style N fill:#dcfce7,stroke:#16a34a,color:#14532d
    style P fill:#dcfce7,stroke:#16a34a,color:#14532d
```

---

## 📂 Dataset Description

**Dataset:** UCF50 — Human Action Recognition Dataset

The UCF50 dataset contains videos representing different human activities. For this project, 18 activity classes were selected.

### Selected Activity Classes

| No. | Activity | Videos |
|---:|---|---:|
| 1 | Basketball | 137 |
| 2 | Diving | 153 |
| 3 | HorseRace | 127 |
| 4 | JumpRope | 148 |
| 5 | VolleyballSpiking | 116 |
| 6 | WalkingWithDog | 123 |
| 7 | BenchPress | 160 |
| 8 | Biking | 145 |
| 9 | GolfSwing | 142 |
| 10 | HighJump | 123 |
| 11 | Kayaking | 157 |
| 12 | PullUps | 120 |
| 13 | PushUps | 106 |
| 14 | RopeClimbing | 130 |
| 15 | SkateBoarding | 120 |
| 16 | SoccerJuggling | 156 |
| 17 | Swing | 137 |
| 18 | TrampolineJumping | 119 |
| | **Total** | **2,419** |

### Dataset Distribution

```mermaid
xychart-beta
    title "Video Distribution Across 18 Activity Classes"
    x-axis ["Basketball", "Diving", "HorseRace", "JumpRope", "Volleyball", "WalkingDog", "BenchPress", "Biking", "GolfSwing", "HighJump", "Kayaking", "PullUps", "PushUps", "RopeClimb", "SkateBoard", "SoccerJuggle", "Swing", "Trampoline"]
    y-axis "Number of Videos" 0 --> 180
    bar [137, 153, 127, 148, 116, 123, 160, 145, 142, 123, 157, 120, 106, 130, 120, 156, 137, 119]
```

Dataset source: [UCF50 Human Action Recognition Dataset](https://www.crcv.ucf.edu/data/UCF50.php)

---

## ⚙️ Data Preprocessing

Video preprocessing is an important step because videos contain varying numbers of frames and resolutions.

The following preprocessing operations were implemented:

1. **Video loading:** OpenCV was used to read video files.
2. **Frame extraction:** 20 frames were extracted from each video.
3. **Resizing:** Each frame was resized to 64 × 64 pixels.
4. **Normalization:** Pixel values were scaled to the range [0, 1].
5. **Sequence construction:** Frames were combined into fixed-length video sequences.
6. **Label encoding:** Activity labels were converted into one-hot encoded vectors.
7. **Dataset splitting:** Data was divided into 80% training and 20% validation/test-as-validation samples.

### Input Tensor

```text
X Shape: (2419, 20, 64, 64, 3)
Y Shape: (2419, 18)
```

| Dataset | Samples |
|---|---:|
| Training | 1,935 |
| Validation / Test Split | 484 |
| Total | 2,419 |

---

## 📊 Model Training and Performance

The CNN + LSTM model was trained for 10 epochs using the Adam optimizer with a learning rate of 0.0005.

### Training Configuration

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam |
| Learning Rate | 0.0005 |
| Loss Function | Categorical Crossentropy |
| Batch Size | 4 |
| Epochs | 10 |
| Dropout | 0.5 |
| Output Classes | 18 |

### Training Results

| Epoch | Training Accuracy | Validation Accuracy |
|---:|---:|---:|
| 1 | 24.70% | 45.66% |
| 2 | 45.94% | 60.74% |
| 3 | 60.52% | 69.21% |
| 4 | 72.45% | 72.73% |
| 5 | 78.91% | 74.38% |
| 6 | 85.01% | 73.14% |
| 7 | 90.75% | 79.96% |
| 8 | 90.96% | 80.37% |
| 9 | 94.37% | 79.96% |
| 10 | **95.30%** | **82.44%** |

### Final Performance

| Metric | Result |
|---|---:|
| Training Accuracy | **95.30%** |
| Validation Accuracy | **82.44%** |
| Final Training Loss | 0.2122 |
| Final Validation Loss | 0.6441 |

> **Evaluation note:** The 484-sample holdout split was supplied as `validation_data` during training. Therefore, 82.44% is the final validation accuracy, not an independently evaluated untouched test-set result.

### Training and Validation Accuracy

```mermaid
xychart-beta
    title "Training vs Validation Accuracy"
    x-axis "Epoch" [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    y-axis "Accuracy (%)" 0 --> 100
    line [24.70, 45.94, 60.52, 72.45, 78.91, 85.01, 90.75, 90.96, 94.37, 95.30]
    line [45.66, 60.74, 69.21, 72.73, 74.38, 73.14, 79.96, 80.37, 79.96, 82.44]
```

*Line 1: Training accuracy | Line 2: Validation accuracy.*

### Training and Validation Loss

```mermaid
xychart-beta
    title "Training vs Validation Loss"
    x-axis "Epoch" [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    y-axis "Loss" 0 --> 3
    line [2.5248, 1.7681, 1.3235, 0.9728, 0.7539, 0.5525, 0.3856, 0.3367, 0.2469, 0.2122]
    line [2.0304, 1.4272, 1.1696, 0.9750, 0.9468, 0.9010, 0.7090, 0.7037, 0.6762, 0.6441]
```

*Line 1: Training loss | Line 2: Validation loss.*

---

## 🛠️ Core Implementation Techniques

| Area | Techniques Used |
|---|---|
| Video Processing | Frame extraction using OpenCV |
| Image Preprocessing | Resizing (64 × 64), pixel normalization |
| Spatial Learning | CNN, Conv2D, MaxPooling2D |
| Temporal Learning | LSTM, sequential feature learning |
| Feature Transformation | TimeDistributed, Flatten |
| Regularization | Dropout (0.5) |
| Classification | Dense layer, Softmax |
| Label Processing | One-Hot Encoding |
| Optimization | Adam optimizer |
| Model Evaluation | Accuracy, loss, training/validation curves |

---

## 📁 Project Structure

```text
Automated-Human-Behavior-Recognition/
│
├── Automated_Human_Behavior_Recognition.ipynb
│
├── README.md
│
└── results/
    ├── training_accuracy.png
    ├── training_loss.png
    └── sample_predictions.png
```

*The `results/` directory is a suggested organization for exported visualizations; include it only after adding those files to your repository.*

---

## 🚀 How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Automated-Human-Behavior-Recognition.git
```

### 2. Install Dependencies

```bash
pip install tensorflow opencv-python numpy pandas matplotlib scikit-learn
```

### 3. Download the Dataset

Download the UCF50 dataset from the [official dataset page](https://www.crcv.ucf.edu/data/UCF50.php).

Configure the dataset path in the notebook according to your environment.

### 4. Run the Notebook

Open `Automated_Human_Behavior_Recognition.ipynb` in Kaggle or Jupyter Notebook.

Execute the notebook cells sequentially to:

- Load and explore the dataset.
- Extract and preprocess video frames.
- Prepare training and validation data.
- Build the CNN + LSTM architecture.
- Train and evaluate the model.
- Visualize training performance.
- Generate sample activity predictions.

---

## 🔮 Future Enhancements

The current implementation establishes a working CNN + LSTM video classification pipeline. The following improvements can extend the project:

- [ ] Generate a confusion matrix to analyze class-wise performance.
- [ ] Evaluate precision, recall, F1-score, and top-5 accuracy.
- [ ] Introduce stratified splitting and independent test-set evaluation.
- [ ] Compare CNN-only, CNN + LSTM, and BiLSTM architectures.
- [ ] Experiment with pretrained CNN backbones such as MobileNetV2 and ResNet50.
- [ ] Apply data augmentation and hyperparameter optimization.
- [ ] Save and export the trained model for independent inference.
- [ ] Build a Streamlit application for video upload and activity prediction.
- [ ] Optimize inference speed for real-time activity recognition.

---

## 💡 Key Learning Outcomes

Through this project, I gained practical experience in:

- Understanding the difference between spatial and temporal feature learning.
- Applying CNNs to extract visual information from video frames.
- Using LSTM networks to model sequential dependencies.
- Implementing `TimeDistributed` layers for video-based deep learning.
- Building an end-to-end video preprocessing pipeline using OpenCV.
- Training, validating, and analyzing a multi-class deep learning model.
- Interpreting training and validation accuracy and loss curves.

---

## 👨‍💻 Author

**Sushil Kumar**

M.Tech — Operations Research & Data Analytics  
Indian Institute of Technology, Kharagpur

- **GitHub:** [su1sh2il](https://github.com/su1sh2il)
- **LinkedIn:** [LinkedIn](https://www.linkedin.com/in/sushil-kumar-66765b421/)

---

<p align="center">
  <strong>Exploring the intersection of Deep Learning, Computer Vision, and Intelligent Systems.</strong>
</p>
