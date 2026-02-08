import cv2
import mediapipe as mp
import mediapipe.tasks.python.vision

def main():
    # 1. 検出器の設定
    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

if __name__ == "__main__":
    main()
