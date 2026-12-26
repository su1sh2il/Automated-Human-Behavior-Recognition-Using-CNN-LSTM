# 🎥 Automated Human Behavior Recognition Using CNN + LSTM

<p align="center">
  <strong>Deep Learning | Computer Vision | Video Classification | CNN | LSTM</strong>
</p>

<p align="center">
  A deep learning project that recognizes human activities from video sequences using a hybrid CNN + LSTM architecture.
</p>

## 🛠️ Tools & Technologies

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python" />
  <img src="https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?logo=tensorflow" />
  <img src="https://img.shields.io/badge/Keras-Neural%20Networks-red?logo=keras" />
  <img src="https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv" />
  <img src="https://img.shields.io/badge/NumPy-Numerical%20Computing-blue?logo=numpy" />
  <img src="https://img.shields.io/badge/Matplotlib-Visualization-yellow?logo=plotly" />
  <img src="https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange?logo=scikitlearn" />
  <img src="https://img.shields.io/badge/Kaggle-Development%20Environment-20BEFF?logo=kaggle" />
</p>

---

## 📌 Project Overview

Human Activity Recognition (HAR) is an important application of computer vision that enables machines to understand and classify human activities from visual data.

This project implements an **Automated Human Behavior Recognition System** using a combination of **Convolutional Neural Networks (CNN)** and **Long Short-Term Memory (LSTM)** networks.

The CNN extracts spatial features from individual video frames, while the LSTM learns temporal patterns and relationships across the sequence of frames. By combining both architectures, the model learns to recognize different human activities from video input.

The model is trained to classify videos into **18 selected human activity categories** from the UCF50 dataset.

## 🎯 Project Objectives

- Build a deep learning model for human activity recognition from video sequences.
- Extract spatial features from video frames using CNN layers.
- Learn temporal dependencies using an LSTM network.
- Classify videos into 18 different human activity categories.
- Visualize model architecture, training performance, and sample predictions.

## ⚙️ End-to-End Project Workflow

The following workflow illustrates the complete pipeline, from raw video input to human activity prediction.

```mermaid
flowchart TD
    A(["🎬 UCF50 Video Dataset"]) --> B["📂 Select 18 Activity Classes"]
    B --> C["🎞️ Video Loading & Frame Extraction"]
    C --> D["🖼️ Resize Frames<br/>64 × 64 Pixels"]
    D --> E["⚖️ Normalize Pixel Values<br/>0–1"]
    E --> F["🔢 Build 20-Frame Sequences"]
    F --> G["🏷️ One-Hot Encode Labels"]
    G --> H["✂️ Train-Test Split"]

    H --> I["🧠 CNN Feature Extraction"]
    I --> J["⏱️ LSTM Temporal Learning"]
    J --> K["🛡️ Dropout Regularization"]
    K --> L["🎯 Softmax Classification"]

    L --> M["🚀 Model Training<br/>Adam Optimizer"]
    M --> N["📊 Accuracy & Loss Visualization"]
    N --> O["🔍 Activity Prediction"]
    O --> P(["✅ Predicted Human Activity"])

    classDef input fill:#dbeafe,stroke:#2563eb,color:#172554,stroke-width:2px
    classDef preprocessing fill:#fef3c7,stroke:#d97706,color:#78350f,stroke-width:2px
    classDef model fill:#ede9fe,stroke:#7c3aed,color:#3b0764,stroke-width:2px
    classDef training fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px
    classDef output fill:#fce7f3,stroke:#db2777,color:#831843,stroke-width:2px

    class A,B input
    class C,D,E,F,G,H preprocessing
    class I,J,K,L model
    class M,N training
    class O,P output
```

## 🧠 Model Architecture

The project uses a hybrid **CNN + LSTM architecture** to learn both spatial and temporal features from video sequences.

```mermaid
flowchart TD
    A(["🎞️ Input Video Sequence<br/>20 × 64 × 64 × 3"])
    A --> B["TimeDistributed Conv2D<br/>32 Filters | 3 × 3 | ReLU"]
    B --> C["TimeDistributed MaxPooling2D<br/>2 × 2"]
    C --> D["TimeDistributed Conv2D<br/>64 Filters | 3 × 3 | ReLU"]
    D --> E["TimeDistributed MaxPooling2D<br/>2 × 2"]
    E --> F["TimeDistributed Flatten"]
    F --> G["LSTM Layer<br/>64 Units"]
    G --> H["Dropout<br/>Rate = 0.5"]
    H --> I["Dense Layer<br/>18 Neurons | Softmax"]
    I --> J(["🎯 Human Activity Prediction"])

    classDef input fill:#dbeafe,stroke:#2563eb,color:#172554,stroke-width:2px
    classDef cnn fill:#ede9fe,stroke:#7c3aed,color:#3b0764,stroke-width:2px
    classDef lstm fill:#ffedd5,stroke:#ea580c,color:#7c2d12,stroke-width:2px
    classDef output fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px

    class A input
    class B,C,D,E,F cnn
    class G,H lstm
    class I,J output
```

### How the Architecture Works

**1. CNN – Spatial Feature Extraction**

CNN layers process each video frame independently to extract spatial features such as shapes, objects, edges, and visual patterns.

**2. TimeDistributed Layer**

The `TimeDistributed` wrapper applies the same CNN operations independently to every frame in the video sequence while preserving the temporal dimension.

**3. LSTM – Temporal Feature Learning**

The LSTM layer learns sequential relationships between extracted frame features. It helps the model understand how visual information changes over time.

**4. Dropout**

A dropout layer with a rate of 0.5 is used to reduce overfitting during training.

**5. Dense + Softmax**

The final dense layer contains 18 neurons with a Softmax activation function to predict the probability of each activity class.

### Architecture Summary

| Layer | Configuration | Purpose |
|---|---|---|
| Input | 20 × 64 × 64 × 3 | Video frame sequence |
| TimeDistributed Conv2D | 32 filters, 3 × 3, ReLU | Spatial feature extraction |
| TimeDistributed MaxPooling2D | 2 × 2 | Spatial downsampling |
| TimeDistributed Conv2D | 64 filters, 3 × 3, ReLU | Deeper feature extraction |
| TimeDistributed MaxPooling2D | 2 × 2 | Spatial downsampling |
| TimeDistributed Flatten | Flatten | Convert features into vectors |
| LSTM | 64 units | Temporal sequence learning |
| Dropout | 0.5 | Regularization |
| Dense | 18 neurons, Softmax | Activity classification |

## 🗂️ Dataset

**Dataset:** UCF50 Human Action Recognition Dataset

The project uses 18 selected classes from the UCF50 dataset.

| No. | Activity Class | No. | Activity Class |
|---:|---|---:|---|
| 1 | Basketball | 10 | HighJump |
| 2 | Diving | 11 | Kayaking |
| 3 | HorseRace | 12 | PullUps |
| 4 | JumpRope | 13 | PushUps |
| 5 | VolleyballSpiking | 14 | RopeClimbing |
| 6 | WalkingWithDog | 15 | SkateBoarding |
| 7 | BenchPress | 16 | SoccerJuggling |
| 8 | Biking | 17 | Swing |
| 9 | GolfSwing | 18 | TrampolineJumping |

**Dataset Structure:**

```text
UCF50/
│
├── Basketball/
│   ├── video_1.avi
│   ├── video_2.avi
│   └── ...
│
├── Diving/
├── HorseRace/
├── JumpRope/
├── VolleyballSpiking/
├── WalkingWithDog/
├── BenchPress/
├── Biking/
├── GolfSwing/
├── HighJump/
├── Kayaking/
├── PullUps/
├── PushUps/
├── RopeClimbing/
├── SkateBoarding/
├── SoccerJuggling/
├── Swing/
└── TrampolineJumping/
```

The dataset is organized into class-specific folders, where each folder contains videos belonging to that activity.

## 🔄 Data Preprocessing

The following preprocessing operations are performed:

1. Load videos from the selected UCF50 activity folders.
2. Extract a sequence of 20 frames from each video.
3. Resize each frame to 64 × 64 pixels.
4. Normalize pixel values by dividing by 255.
5. Pad shorter extracted sequences by repeating the last available frame.
6. Convert activity labels into one-hot encoded vectors.
7. Split the dataset into training and testing subsets.

**Input Tensor Shape:**

```text
(Number of Videos, 20, 64, 64, 3)
```

**Output Tensor Shape:**

```text
(Number of Videos, 18)
```

## 🚀 Model Training

The model is trained using the following configuration:

| Parameter | Value |
|---|---|
| Model | CNN + LSTM |
| Input Frames | 20 |
| Frame Resolution | 64 × 64 |
| Color Channels | 3 |
| Number of Classes | 18 |
| Batch Size | 4 |
| Epochs | 10 |
| Optimizer | Adam |
| Learning Rate | 0.0005 |
| Loss Function | Categorical Crossentropy |
| Evaluation Metric | Accuracy |
| Dropout Rate | 0.5 |

The model uses categorical crossentropy for multi-class classification and Adam for optimization.

## 📊 Model Performance Visualization

The project visualizes training and validation performance using Matplotlib.

**Training vs Validation Accuracy**

The accuracy plot helps monitor the model's learning progress across epochs.

**Training vs Validation Loss**

The loss plot helps understand how the model's prediction error changes during training.

These visualizations are used to observe learning behavior and potential overfitting.

## 🔍 Prediction and Results

After training, the model predicts activity labels for five randomly selected samples from the test subset.

For each selected video, the project displays:

- The actual activity label.
- The predicted activity label.
- A representative middle frame from the video.

This provides a visual comparison between actual and predicted human activities.

> **Validation Accuracy:** 82.44% after 10 epochs.

> Note: Precision, recall, F1-score, and confusion matrix are not currently calculated in the notebook. The test split is used as validation data during training.

## 📁 Project Structure

```text
Automated-Human-Behavior-Recognition/
│
├── realistic-action-recognation.ipynb
│
└── README.md
```

## 💻 Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Automated-Human-Behavior-Recognition.git
```

### 2. Navigate to the Project Directory

```bash
cd Automated-Human-Behavior-Recognition
```

### 3. Install Required Libraries

```bash
pip install tensorflow opencv-python numpy matplotlib scikit-learn
```

### 4. Open the Notebook

Open `realistic-action-recognation.ipynb` using Jupyter Notebook or Google Colab.

### 5. Configure the Dataset

Download or access the UCF50 dataset and update the `dataset_path` variable in the notebook to point to your dataset directory.

### 6. Run the Notebook

Execute the notebook cells sequentially to:

- Load and explore the dataset.
- Extract video frames.
- Prepare training data.
- Build the CNN + LSTM model.
- Train the model.
- Visualize training performance.
- Generate activity predictions.

## ⚠️ Current Limitations

- The model currently supports 18 selected activity classes rather than all 50 UCF50 classes.
- The number of extracted frames is fixed at 20.
- The frame resolution is limited to 64 × 64 pixels.
- The notebook does not currently include a separate final evaluation dataset.
- The current implementation does not include a deployed web application or real-time video prediction interface.

## 🔮 Future Improvements

- Extend classification to all 50 UCF50 activity classes.
- Experiment with data augmentation techniques.
- Improve temporal feature extraction and sequence modeling.
- Explore 3D CNN architectures for spatiotemporal feature learning.
- Add a confusion matrix and precision, recall, and F1-score evaluation.
- Develop an interface for predicting activities from user-uploaded videos.
- Explore real-time human activity recognition.

## 👨‍💻 Author

**Sushil Kumar**

M.Tech – Operations Research & Data Analytics  
Indian Institute of Technology (IIT) Kharagpur

**Areas of Interest:** Artificial Intelligence | Machine Learning | Deep Learning | Data Science

---

<p align="center">
  ⭐ If you find this project interesting, consider giving the repository a star!
</p>
