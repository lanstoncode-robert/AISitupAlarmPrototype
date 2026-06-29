# AI-Powered Sit-Up Alarm Clock Engine

An intelligent, real-time fitness alarm system driven by computer vision and deep learning. This repository contains the complete development pipeline for an AI-powered system that uses **TensorFlow Lite (TFLite)** and Google's **MoveNet Lightning** human pose estimation model to track posture, evaluate sit-up mechanics, and control a persistent, non-blocking hardware alarm.

---

## 📌 Project Overview & System Workmap

The goal of this project is to build an un-bypassable alarm system that forces behavioral compliance. The alarm initiates an audio siren that will **not** deactivate until the user successfully performs exactly **5 complete, verified sit-ups** in front of a camera feed.

```text
[Trigger Alarm] ──> [Play Loop Siren & Init Feed] ──> [Run Local TFLite MoveNet]
                                                               │
   ┌───────────────────────────────────────────────────────────┘
   ▼
[Extract Joint Nodes] ──> [Trigonometric Inverse Cosine] ──> [Evaluate Hip Angle]
                                                               │
   ┌───────────────────────────────────────────────────────────┘
   ▼
Angle > 130° ? ───> Set Tracking State to "DOWN"
   │
Angle < 75° AND State is "DOWN" ? ───> [Validate Time Debounce (1.5s)]
                                                   │
   ┌───────────────────────────────────────────────┘
   ▼
[Rep Count + 1] ───> [Trigger System Tone Alert] ───> [Target Met (5)?]
                                                               │
             ┌─────────────────────────────────────────────────┤
             ▼                                                 ▼
          ( YES )                                           ( NO )
             │                                                 │
   [Deactivate Audio Mixer]                           [Keep Ringing Engine]
             │                                                 │
   [Export Video Archive]                               [Process Next Frame]
```

---

## 🛠️ Environmental Prerequisites

Due to core syntax changes and hardware compilation flags within recent packages, this project strictly targets **Python 3.12.x**. It will not run on Python 3.13+ due to standard library dependency freezes.

To instantiate the exact, crash-proof testing workspace, install the following locked dependencies:

```bash
pip install numpy>=1.26.0,<2.0.0 opencv-python tensorflow pillow ipywidgets notebook pygame
```

---

## 📱 Mobile Camera Provisioning via IP Webcam

To feed a continuous mobile phone camera stream over the local network into the desktop Python engine without developing an Android application from scratch during prototyping, the architecture uses **IP Webcam (by Pavel Khlebovich)** available on the Google Play Store.

Before initiating the broadcast node via **Start Server**, you must apply the following structural configurations within the app menu to guarantee network data compatibility:

### 1. Disable Audio Streams (Critical)
*   **Action:** Navigate to **Audio dependencies** / **Connection settings** and uncheck/turn off **Audio recording**.
*   **Why:** OpenCV's `cv2.VideoCapture` engine is optimized to ingest raw, uncompressed imagery arrays. If the mobile application attempts to interleave a continuous microphone PCM audio packet stream over the exact same network port socket, OpenCV will encounter a buffer format mismatch, causing the desktop thread to drop connection packets or freeze silently on initialization.

### 2. Deactivate Local Broadcasting Security Credentials
*   **Action:** Navigate to **Connection settings** -> **Local broadcasting** -> **Login/password** and delete all input fields to leave them completely blank.
*   **Why:** Enabling access restrictions forces the network connection to require base64 HTTP authentication headers. Leaving it open ensures that your Python `urllib` handshakes and OpenCV network captures connect instantaneously over your local Wi-Fi router space without throwing validation blockades.

### 3. Match Image Resolution Array
*   **Action:** Go to **Video preferences** -> **Video resolution** and select **640x480** or **1280x720**.
*   **Why:** Streaming at high configurations like 1080p or 4K completely saturates local Wi-Fi router packet queues, generating massive data lag that ruins real-time performance. Since the local MoveNet model downsamples the incoming image matrix into a compact 192x192 tensor structure anyway, a lower 480p mobile resolution maximizes data transfer speeds while preserving joint landmark extraction metrics.

### 4. Direct Endpoint Routing (URL Suffix Configuration)
*   **Action:** Once **Start Server** is active, note the displayed IP handle (e.g., `https://192.168.1.10:8080`). You must append **`/video`** to your targeted string configuration variable inside **Cell 1**:
    ```python
    MOBILE_IP_STREAM = "https://192.168.1"
    ```
*   **Why:** Accessing the base URL merely serves an interactive web interface intended for browsers. Appending the `/video` routing suffix instructs the mobile server to output a pure, raw MJPEG streaming loop directly into your Python processing matrix.

---

## 🔬 Core Code Contexts: What is Done & Why

### 1. Mathematical Posture Isolation Engine (`calculate_angle`)
*   **What is done:** Joint locations for the active side profile (`shoulder`, `hip`, `knee`) are mapped into structural NumPy arrays. The angular vector divergence is extracted using an explicit coordinate separation sequence inside a dual-parameter inverse tangent calculation: `np.arctan2(c[1] - b[1], c[0] - b[0])`.
*   **Why it is done:** Legacy computer vision pipelines frequently struggle when users face the lens diagonally, or when ambient lighting creates pixel noise. By isolating structural points from the single highest-confidence hemisphere (left vs. right profiles), the engine extracts joint kinematics without requiring static body tracking alignment. 
*   **NumPy 2.0+ Compatibility Note:** The tracking logic explicitly uses lower-case math properties (`np.pi`) rather than capital parameters (`np.PI`) to avoid system termination errors under strict modern environment compiler constraints.

### 2. Time-Based Anti-Jitter Debouncer
*   **What is done:** A time tracking filter (`DEBOUNCE_DELAY = 1.5`) restricts multi-increment state execution paths. Once a successful rep registers, the loop applies a hard 1.5-second lock on the validation counter.
*   **Why it is done:** Pose estimation models experience small millimeter frame shakes at terminal extension limits. Without a temporal lock, a single structural shake at an angle of 74° would cause the loop to rapidly count 3 to 4 duplicate repetitions in less than 20 milliseconds, completing the alarm mission incorrectly without the user completing physical work.

### 3. Asynchronous Live Mobile Wi-Fi Streaming Pipeline
*   **What is done:** The desktop engine bypasses heavy on-device processing by turning a phone into a remote Wi-Fi lens via an IP Webcam utility. The connection uses unverified SSL contexts (`ssl._create_unverified_context()`) to safely read video frames over local network ports.
*   **Why it is done:** Connecting to network streams can trigger immediate 30-second system freezes if a phone drops connection or changes its IP address. Implementing network-ping contexts prevents thread locks, while setting `cv2.CAP_PROP_BUFFERSIZE` to `1` forces the frame analyzer to drop old over-the-air packets, ensuring **zero tracking latency** during exercise testing.

### 4. Hardware-Buffered Alarm Mixer
*   **What is done:** Sound outputs are controlled using paced intervals (`BEEP_INTERVAL = 0.4`) and dedicated playback drivers (like `Pygame` or `winsound`), separating audio execution from frame capture loops.
*   **Why it is done:** If a computer attempts to ring a system bell on every single video loop, the audio hardware driver buffer becomes instantly overloaded. This causes the desktop to silently freeze, drop video frames, or drop the sound completely. Pacing out the audio pulses keeps tracking fluid and ensures the alarm sound is continuous.

### 5. Automated Local Session Video Recorder & HTML5 Player
*   **What is done:** The system initializes an active background stream compilation layer via `cv2.VideoWriter`. Every video matrix frame, complete with bone tracking overlays, joint metrics, and rep totals, is compiled to a local disk file (`workout_output.mp4`). Upon alarm deactivation, an HTML5 player container is generated dynamically inside the notebook cells.
*   **Why it is done:** This provides a reliable historical review of the exercise. Users can review their workout inside the Jupyter Notebook layout immediately after completion to verify the model's physical angle triggers and fine-tune their camera position.

---

## 🚀 Native Mobile Android Application Roadmap

Once the Python tracking variables and kinematics are fully validated inside the Jupyter workspace, the system is designed to transition directly into a standalone mobile application.

```text
 [VS Code Workspace Prototype]
              │
              ▼ (Export Model Architecture)
 [Drop 'movenet.tflite' into 'assets/']
              │
              ▼ (Integrate Native Android Media Controllers)
 [Bind Android CameraX Frame Stream Analyzer Layers]
              │
              ▼ (Replicate Kotlin Kinematic Methods)
 [Map PointF Matrices into Native calculateAngle Controllers]
              │
              ▼ (Hardware Execution Control)
"# AISitupAlarmPrototype" 
"# AISitupAlarmPrototype" 
