import cv2
import mediapipe as mp
import numpy as np

# --- 設定 ---
POSE_MODEL_PATH = 'pose_landmarker_heavy.task'  # ポーズモデルのパス
HAND_MODEL_PATH = 'hand_landmarker.task'        # 手モデルのパス
INPUT_VIDEO = 'WIN_20260202_20_49_15_Pro.mp4'    # 入力動画のパス
OUTPUT_VIDEO = 'output_pose_hands.mp4'          # 出力動画の保存先

# ポーズランドマークの接続関係（MediaPipe Pose の標準）
POSE_CONNECTIONS = mp.tasks.vision.PoseLandmarksConnections.POSE_LANDMARKS

HAND_CONNECTIONS = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS

def draw_pose_landmarks_on_image(rgb_image, detection_result):
    """ポーズ検出結果を画像に描画する関数"""
    pose_landmarks_list = detection_result.pose_landmarks
    annotated_image = np.copy(rgb_image)
    h, w, _ = annotated_image.shape

    # 検出された各ポーズに対して描画
    for pose_landmarks in pose_landmarks_list:
        # ランドマークの点を描画
        for landmark in pose_landmarks:
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            cv2.circle(annotated_image, (x, y), 5, (0, 255, 0), -1)

        # 接続線を描画
        for connection in POSE_CONNECTIONS:
            start_idx = connection.start
            end_idx = connection.end
            if start_idx < len(pose_landmarks) and end_idx < len(pose_landmarks):
                start = pose_landmarks[start_idx]
                end = pose_landmarks[end_idx]
                start_point = (int(start.x * w), int(start.y * h))
                end_point = (int(end.x * w), int(end.y * h))
                cv2.line(annotated_image, start_point, end_point, (255, 0, 0), 2)

    return annotated_image

def draw_hand_landmarks_on_image(rgb_image, detection_result):
    """手検出結果を画像に描画する関数"""
    hand_landmarks_list = detection_result.hand_landmarks
    annotated_image = np.copy(rgb_image)
    h, w, _ = annotated_image.shape

    for hand_landmarks in hand_landmarks_list:
        for landmark in hand_landmarks:
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            cv2.circle(annotated_image, (x, y), 4, (0, 255, 255), -1)

        for connection in HAND_CONNECTIONS:
            start_idx = connection.start
            end_idx = connection.end
            if start_idx < len(hand_landmarks) and end_idx < len(hand_landmarks):
                start = hand_landmarks[start_idx]
                end = hand_landmarks[end_idx]
                start_point = (int(start.x * w), int(start.y * h))
                end_point = (int(end.x * w), int(end.y * h))
                cv2.line(annotated_image, start_point, end_point, (0, 128, 255), 2)

    return annotated_image

def main():
    # 1. 検出器の設定
    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    pose_options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=POSE_MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO
    )

    hand_options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=HAND_MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=2
    )

    # 2. 動画の読み込み
    cap = cv2.VideoCapture(INPUT_VIDEO)
    if not cap.isOpened():
        print(f"エラー: {INPUT_VIDEO} を開けません。")
        return

    # 動画の情報取得
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"動画情報: {width}x{height}, {fps}fps, {total_frames}フレーム")

    # 3. 出力動画の設定
    fourcc = cv2.VideoWriter.fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

    # 4. 検出器の初期化
    with PoseLandmarker.create_from_options(pose_options) as pose_landmarker, \
         HandLandmarker.create_from_options(hand_options) as hand_landmarker:
        frame_count = 0
        
        print("ポーズと手の検出を開始...")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            if frame_count % 30 == 0:
                print(f"処理中: {frame_count}/{total_frames} フレーム")
            
            # OpenCV(BGR)からMediaPipe(RGB)に変換
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            
            # タイムスタンプを計算（ミリ秒）
            timestamp_ms = int(frame_count * (1000 / fps))
            
            # ポーズ検出と手検出を実行
            pose_result = pose_landmarker.detect_for_video(mp_image, timestamp_ms)
            hand_result = hand_landmarker.detect_for_video(mp_image, timestamp_ms)

            # 結果の描画（同じフレームに重ねる）
            annotated_frame = frame_rgb
            if pose_result.pose_landmarks:
                annotated_frame = draw_pose_landmarks_on_image(annotated_frame, pose_result)
            if hand_result.hand_landmarks:
                annotated_frame = draw_hand_landmarks_on_image(annotated_frame, hand_result)

            result_bgr = cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR)
            
            # フレームを出力動画に書き込み
            out.write(result_bgr)
            
            # リアルタイムプレビュー（オプション）オフ
            # cv2.imshow('Pose + Hands Detection', result_bgr)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("中断されました。")
                break
        
        # 5. 後処理
        cap.release()
        out.release()
        cv2.destroyAllWindows()
        
        print(f"完了！結果を {OUTPUT_VIDEO} に保存しました。")
        print(f"処理フレーム数: {frame_count}/{total_frames}")

if __name__ == "__main__":
    main()
