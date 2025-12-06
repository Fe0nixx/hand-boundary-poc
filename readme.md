# Hand Boundary Interaction – POC

This project demonstrates a real-time hand–boundary interaction system using a webcam.
The system tracks the user’s fingertip using classical computer vision techniques and
detects when the hand approaches or touches a virtual object on the screen.

## Features
- Real-time fingertip tracking (no MediaPipe / OpenPose)
- Classical CV: skin color segmentation, contours
- Virtual on-screen boundary (rectangle)
- Distance-based interaction states:
  - SAFE
  - WARNING
  - DANGER (shows "DANGER DANGER")
- Runs on CPU at real-time FPS (~25–30 FPS)

## Tech Stack
- Python
- OpenCV
- NumPy

## How It Works
1. Webcam frames are captured and converted to HSV.
2. Skin regions are segmented using color thresholding.
3. The largest contour is assumed to be the hand.
4. Fingertip is detected as the top-most contour point.
5. Distance from fingertip to the virtual boundary edges is computed.
6. Interaction state is classified as SAFE / WARNING / DANGER.
7. Visual feedback is overlaid on the live video feed.

## How to Run
```bash
pip install -r requirements.txt
python main.py
