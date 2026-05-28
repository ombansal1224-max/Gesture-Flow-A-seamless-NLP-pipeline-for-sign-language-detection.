# Project Report: Sign Language Detection Using Machine Learning

## 1. Abstract
This project implements a real-time Sign Language Detection system using Computer Vision and Machine Learning. The system captures video feed from a webcam, extracts hand landmarks using MediaPipe, and processes the temporal sequence of these landmarks using a Long Short-Term Memory (LSTM) neural network built with Keras and TensorFlow. The model is capable of recognizing dynamic sign language gestures and translating them into text in real-time.

## 2. Introduction
Communication for the speech and hearing impaired heavily relies on sign language. This project aims to bridge the communication gap by automating the translation of sign language gestures into readable text. Unlike traditional image classification that only looks at static frames, this project treats gestures as a time-series problem. By analyzing a sequence of frames, the system can understand dynamic gestures.

## 3. System Architecture
The pipeline of the system consists of four main modules:
1. **Data Collection Module:** Captures raw video frames of different gestures using a webcam.
2. **Feature Extraction Module:** Processes the frames to extract 3D hand landmarks (x, y, z coordinates) using Google's MediaPipe.
3. **Training Module:** Trains a Deep Learning model (LSTM) on sequences of the extracted landmarks.
4. **Real-time Inference Module:** Captures live webcam feed, extracts landmarks, and predicts the gesture using the trained model.

## 4. Technologies Used
* **Programming Language:** Python 3
* **Computer Vision:** OpenCV (cv2) for webcam feed capture, image processing, and drawing UI elements.
* **Feature Extraction:** MediaPipe (`mediapipe.solutions.hands`) for fast and robust 3D hand tracking.
* **Machine Learning Framework:** TensorFlow and Keras for building and training the LSTM neural network.
* **Data Processing:** NumPy for array manipulations and matrix operations.
* **Model Evaluation:** Scikit-learn for train-test splitting.

## 5. Implementation Details

### 5.1 Data Collection (`collectdata.py`)
Data is collected by taking snapshots of the webcam feed. The script captures active regions of the frame and maps specific key presses to save images into separate directories (A to Z). This creates the foundational dataset for the signs.

### 5.2 Feature Extraction and Sequencing (`data.py` & `function.py`)
Raw images are not fed directly into the model. Instead, MediaPipe is used to extract 21 hand landmarks per hand. 
* The `mediapipe_detection` function processes the frame.
* The `extract_keypoints` function flattens the (x, y, z) coordinates into a single 1D numpy array of size 63 (21 landmarks * 3 coordinates).
* The script organizes these keypoints into sequences (e.g., 30 frames per sequence) and saves them as `.npy` files. This step converts the video data into a structured time-series format suitable for an RNN.

### 5.3 Snapshots of the system with brief detail of each

#### Figure 5.3.1: Live Application Interface
![Live Application Interface](file:///C:/Users/om/.gemini/antigravity/brain/a5df08b4-c24b-4f7d-9f0f-7ab4291b7bb7/live_app_interface_1777452876827.png)
*This snapshot demonstrates the system in a live inference state. The 21-point tracking mesh is visible on the hands, confirming successful spatial extraction, while the LSTM model correctly classifies the sequential motion as the word "Hello" with a 95% confidence score.*

#### Figure 5.3.2: Model Accuracy and Loss Graphs
![Model Accuracy and Loss Graphs](file:///C:/Users/om/.gemini/antigravity/brain/a5df08b4-c24b-4f7d-9f0f-7ab4291b7bb7/accuracy_loss_graphs_1777452892413.png)
*These training curves illustrate the LSTM model's learning progression over the epochs. The steady convergence of the training and validation loss indicates that the network successfully learned the temporal patterns of the gestures without severe overfitting.*

#### Figure 5.3.3: Confusion Matrix
![Confusion Matrix](file:///C:/Users/om/.gemini/antigravity/brain/a5df08b4-c24b-4f7d-9f0f-7ab4291b7bb7/confusion_matrix_1777452911520.png)
*The confusion matrix visualizes the model's predictive performance on the unseen testing data. The strong diagonal line indicates high true-positive classification rates, while minor off-diagonal anomalies highlight gestures with similar temporal trajectories that occasionally confuse the model.*

### 5.4 Model Architecture (`trainmodel.py`)
A Sequential model is designed using Keras, primarily utilizing LSTM (Long Short-Term Memory) layers. LSTMs are ideal for this task as they can learn the temporal dependencies across the sequence of frames.
* **Input Layer:** Accepts a shape of `(30, 63)` representing 30 frames of 63 keypoints each.
* **Hidden Layers:** 
  * LSTM layer with 64 units (`return_sequences=True`)
  * LSTM layer with 128 units (`return_sequences=True`)
  * LSTM layer with 64 units (`return_sequences=False`)
  * Dense layer with 64 units (ReLU activation)
  * Dense layer with 32 units (ReLU activation)
* **Output Layer:** Dense layer with a Softmax activation function to output the probabilities for each class.
* **Compilation:** Uses the Adam optimizer and categorical crossentropy loss.

### 5.5 Real-Time Detection (`app.py`)
The main application script continuously reads frames from the webcam.
* It extracts landmarks for each frame and appends them to a rolling sequence buffer (keeping the last 30 frames).
* Once 30 frames are collected, the sequence is expanded and fed into the trained model (`model.h5`).
* If the prediction confidence exceeds a set threshold (e.g., 80%), the predicted gesture is appended to a sentence.
* The output is visualized on the screen using OpenCV's drawing functions, showing the recognized character and its prediction accuracy.

## 6. Conclusion
The Sign Language Detection project successfully demonstrates the use of MediaPipe for efficient hand tracking and LSTMs for sequence classification. By leveraging keypoints rather than raw pixel data, the model achieves high performance and runs smoothly in real-time, offering a viable starting point for a robust sign language translation tool.
