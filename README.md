# VoluMotion
Control system volume through hand gestures captured by a webcam.

VoluMotion uses Python, OpenCV, and MediaPipe to track hand landmarks in real time, translate finger movements into volume adjustments, and support pinch-to-mute control.

## Features

- **Gesture-based volume control:** adjust volume by changing the distance between your thumb and index finger.
- **Pinch to mute:** hold a pinch for 0.8 seconds to mute; separate your fingers to unmute.
- **Normalised hand tracking:** scale finger distance relative to hand size to reduce sensitivity to distance from the camera.
- **Smoothed volume updates:** apply exponential smoothing to reduce abrupt changes caused by tracking fluctuations.
- **Visual feedback:** display tracked fingertips, a volume bar, and the mute state over the webcam feed.
- **Local processing:** process webcam frames on your device without saving or uploading video.

## Technology

| Component | Technology |
| --- | --- |
| Webcam capture and visual feedback | OpenCV |
| Hand landmark detection | MediaPipe Tasks |
| Numerical mapping | NumPy |
| Windows audio state and mute control | Pycaw |
| Windows volume adjustment | NirCmd |

## Requirements

- Windows
- A webcam
- Python with support for the dependencies below
- Access to the default Windows audio output device

The repository includes the MediaPipe hand landmark model and the NirCmd executable used by the application.

## Installation

Clone the repository:

```bash
git clone https://github.com/beatrizcmguerreiro/VoluMotion.git
cd VoluMotion
```

Create and activate a virtual environment in Windows Command Prompt:

```bat
python -m venv .venv
.venv\Scripts\activate.bat
```

Install the dependencies:

```bash
python -m pip install opencv-python mediapipe numpy pycaw
```

## Run

From the project directory:

```bash
python main.py
```

Keep one hand visible to the webcam, with your thumb and index finger clearly separated.

| Action | Gesture or key |
| --- | --- |
| Increase volume | Move your thumb and index finger apart |
| Decrease volume | Bring your thumb and index finger closer together |
| Mute | Hold a pinch for at least 0.8 seconds |
| Unmute | Separate your fingers beyond the release threshold |
| Exit | Press `Q` or `Esc` while the application window is focused, or close the window |

## How It Works

1. OpenCV captures and mirrors webcam frames.
2. MediaPipe detects landmarks for one hand.
3. The application calculates thumb-to-index distance and normalises it using the distance between the wrist and middle-finger base.
4. The normalised distance is mapped to a target volume between 0% and 100%.
5. An exponential filter smooths the target, and volume commands are limited to one every 80 milliseconds.
6. A separate pinch state tracks the hold duration and release threshold for mute control.
7. OpenCV overlays the gesture markers and volume indicator on the webcam feed.

## Configuration

The following values can be adjusted near the top of `main.py`:

| Setting | Default | Purpose |
| --- | --- | --- |
| `camera_index` | `0` | Select the webcam |
| `minimum_hand_distance` | `0.20` | Normalised distance mapped to 0% volume |
| `maximum_hand_distance` | `1.70` | Normalised distance mapped to 100% volume |
| `volume_update_interval` | `0.08` | Minimum interval between volume commands, in seconds |
| `smoothing_factor` | `0.25` | Balance responsiveness against smoothing |
| `pinch_mute_distance` | `0.22` | Distance threshold for starting a pinch |
| `pinch_release_distance` | `0.35` | Distance threshold for releasing a pinch |
| `pinch_hold_time` | `0.8` | Required pinch duration before muting, in seconds |

A lower smoothing factor produces slower, smoother changes; a higher value makes volume adjustments more responsive.

## Project Structure

```text
VoluMotion/
├── main.py                       # Gesture tracking, visual feedback, and audio control
├── models/
│   └── hand_landmarker.task       # MediaPipe hand landmark model
├── tools/
│   └── nircmd.exe                 # Windows volume-control utility
└── README.md
```

## Limitations

- Windows only: audio integration depends on Pycaw and NirCmd.
- Tracks one hand at a time.
- Detection depends on lighting, hand visibility, and webcam quality.
- Gesture thresholds may need adjustment for your setup.
- The volume bar shows the application's smoothed volume value; external volume changes are not continuously synchronised.

## Acknowledgements

- [OpenCV](https://opencv.org/)
- [MediaPipe](https://github.com/google-ai-edge/mediapipe)
- [NumPy](https://numpy.org/)
- [Pycaw](https://github.com/AndreMiras/pycaw)
- [NirCmd](https://www.nirsoft.net/utils/nircmd.html)
