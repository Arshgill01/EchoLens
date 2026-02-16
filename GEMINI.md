# PROJECT MANIFESTO: EchoLens (Byte 2 Beat Hackathon)

## 1. 🎯 The Objective
We are entering the **Byte 2 Beat Hackathon** with a singular goal: **WIN FIRST PLACE** ($1,500 + ISEF Qualification).

* **Project Name:** EchoLens
* **Tagline:** Real-time Spatiotemporal Analysis & Interpretability for Echocardiograms.
* **Core Domain:** Cardiovascular Disease (CVD) / Computational Medicine.
* **Deadline:** March 1, 2026.

## 2. ⛔ The "Anti-Vision" (Lessons from the Past)
We previously built an *Early Alzheimer's Detection* model. While competent, it failed to win because of specific bottlenecks. **You must avoid these patterns at all costs:**

1.  **NO "Kaggle-Style" Datasets:** We will not use overused, static datasets that judges have seen 100 times.
2.  **NO "Research-Only" Disclaimers:** We are building a *product*, not just a homework assignment. The tool must feel like it could be deployed in a clinic today.
3.  **NO Static Images:** Static 2D MRI slices are not impressive enough. We are moving to **Video (Spatiotemporal Data)**.
4.  **NO Black Boxes:** Accuracy is not enough. We must provide **Interpretability** (visual explanations) for every prediction.

## 3. 🔭 The Vision: EchoLens
**EchoLens** is an AI-powered echocardiogram assistant. It takes raw ultrasound video footage of a beating heart and performs three critical tasks in real-time:
1.  **Quantification:** Automatically calculates the **Ejection Fraction (EF)** (the percentage of blood leaving the heart each time it contracts).
2.  **Detection:** Flags potential **Heart Failure** or cardiomyopathy.
3.  **Visualization:** Uses **Spatiotemporal Grad-CAM** to overlay a heat map on the *moving video*, highlighting exactly which heart walls are struggling to pump.
4.  **Feedback Loop:** Includes a "Doctor-in-the-Loop" feature where clinicians can correct the AI, allowing the model to learn actively.

## 4. 🧠 Technical Architecture & Stack
* **Dataset:** **EchoNet-Dynamic** (Stanford) or **TMED-2**. 10,000+ labeled echocardiogram videos.
* **Language:** Python 3.9+
* **Deep Learning Framework:** PyTorch (TorchVision).
* **Model Architecture:**
    * *Input:* Video Tensor `(Batch, Channels, Frames, Height, Width)`
    * *Backbone:* **R(2+1)D** (ResNet for Video) OR **EfficientNet (Frame-wise) + LSTM/GRU (Temporal)**.
    * *Task:* Regression (EF %) and Classification (Normal vs. Abnormal).
* **Frontend/Demo:** **Streamlit**. It must render video with overlay in near real-time.
* **Interpretability:** **Grad-CAM** adapted for video frames.

---

## 5. 📋 MASTER EXECUTION PLAN

### 🗓️ PHASE 1: Data Acquisition & Pipeline (Days 1-2)
**Goal:** robustly load and process video data.
- [ ] **Task 1.1:** Acquire EchoNet-Dynamic dataset (requires filling out the Stanford request form immediately).
- [ ] **Task 1.2:** Build `data_loader.py`.
    - Create a custom `Dataset` class that handles `.avi` video loading using `cv2` or `torchvision.io`.
    - Implement a sampling strategy: Convert video to a fixed number of frames (e.g., 32 frames per clip).
    - Implement transformations: Resize (112x112), Normalization, Random Temporal shifting.
- [ ] **Task 1.3:** Visualization Check.
    - Create a notebook to display a batch of processed video tensors as a GIF to verify data integrity.

### 🧠 PHASE 2: The Spatiotemporal Model (Days 3-6)
**Goal:** A model that understands *motion*, not just texture.
- [ ] **Task 2.1:** Implement the Backbone.
    - *Option A (Harder/Better):* Load a pretrained R(2+1)D model from `torchvision.models.video`. Modify the final FC layer for 1 output (Regression - EF).
    - *Option B (Fallback):* Build a `CNN_LSTM` class.
        - Pass frames through `EfficientNet-B0`.
        - Pass feature vectors to an `LSTM`.
        - FC layer on the final hidden state.
- [ ] **Task 2.2:** The Training Loop (`train.py`).
    - Loss Function: Use `MSELoss` for Ejection Fraction and `BCEWithLogitsLoss` for Heart Failure detection.
    - Optimization: AdamW with Cosine Annealing scheduler.
- [ ] **Task 2.3:** Initial Training Run.
    - Train on a small subset (10%) to overfit and prove convergence.
    - Scale to full dataset.

### 🔍 PHASE 3: Interpretability Engine (Days 7-9)
**Goal:** The "Wow" Factor.
- [ ] **Task 3.1:** Implement Video Grad-CAM.
    - Hook into the last convolutional layer of the spatial backbone.
    - Generate gradients for the target class (e.g., "Low Ejection Fraction").
- [ ] **Task 3.2:** Overlay Generation.
    - Create a function that takes the raw video frames and the CAM heatmap.
    - Blend them (0.5 weight) using OpenCV `applyColorMap`.
    - Save the output as a new video file.

### 🖥️ PHASE 4: The Product (Streamlit Dashboard) (Days 10-12)
**Goal:** Practicality and User Experience.
- [ ] **Task 4.1:** Basic UI Layout.
    - Sidebar for File Upload (`.avi` / `.mp4`).
    - Main panel split: "Original Echo" vs. "AI Analysis" (Side-by-side).
- [ ] **Task 4.2:** Inference Pipeline.
    - Cache the model loading (`@st.cache_resource`).
    - Process uploaded video on the fly.
- [ ] **Task 4.3:** The "Doctor Feedback" Module.
    - Add a slider: "Doctor's Corrected EF %".
    - Add a "Save Correction" button that logs the data to a local CSV/JSON (simulating a database).
    - Display a metric: "Model Error Rate" vs. "Doctor Consensus".

### 🏆 PHASE 5: The Winning Pitch (Days 13-14)
**Goal:** Presentation and Storytelling.
- [ ] **Task 5.1:** Technical Report (PDF).
    - Write the 3-page PDF required by the hackathon. Focus heavily on "Methodology" (Spatiotemporal analysis) and "Clinical Relevance."
- [ ] **Task 5.2:** Demo Video.
    - Record a walkthrough of the Streamlit app.
    - Voiceover script: "Cardiovascular disease is the #1 killer... Standard diagnosis is manual and slow... EchoLens automates this."
- [ ] **Task 5.3:** README Polish.
    - Badges, GIFs of the heart overlay, clear "How to Run" instructions.

---

## 6. 🤖 Agent Instructions
* **Be Critical:** If I write code that looks like "spaghetti," tell me to refactor it.
* **Prioritize Speed:** Use pretrained weights wherever possible. We are hacking, not researching from scratch.
* **Focus on Visuals:** Whenever we generate outputs, ask: "How does this look to a judge?"
* **Medical Accuracy:** Do not hallucinate medical facts. If unsure about a cardiac term, ask me to verify.