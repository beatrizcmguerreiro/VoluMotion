from __future__ import annotations

import math
import subprocess
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from pycaw.pycaw import AudioUtilities


# config

camera_index = 0

minimum_hand_distance = 0.20
maximum_hand_distance = 1.70

volume_update_interval = 0.08
smoothing_factor = 0.25

pinch_mute_distance = 0.22
pinch_release_distance = 0.35
pinch_hold_time = 0.8

color = (210, 170, 255)

path_nircmd = Path(__file__).parent / "tools" / "nircmd.exe"
path_hand_landmarker = Path(__file__).parent / "models" / "hand_landmarker.task"


# auxiliary functions

# limits a value to the indicated range
def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(value, maximum))


# calculates the euclidean distance between two points
def distance_between_points(
    point1: tuple[float, float],
    point2: tuple[float, float],
) -> float:
    return math.hypot(
        point2[0] - point1[0],
        point2[1] - point1[1],
    )


# converts the distance between thumb and index finger into a volume percentage (0 to 100)
def distance_to_volume(distance: float) -> float:
    distance = clamp(
        distance,
        minimum_hand_distance,
        maximum_hand_distance,
    )

    return float(
        np.interp(
            distance,
            [minimum_hand_distance, maximum_hand_distance],
            [0, 100],
        )
    )


# normalizes the thumb-index distance using the apparent hand size
def normalized_hand_distance(hand_landmarks: list) -> float:
    thumb_point = (
        hand_landmarks[4].x,
        hand_landmarks[4].y,
    )

    index_point = (
        hand_landmarks[8].x,
        hand_landmarks[8].y,
    )

    wrist_point = (
        hand_landmarks[0].x,
        hand_landmarks[0].y,
    )

    middle_finger_base = (
        hand_landmarks[9].x,
        hand_landmarks[9].y,
    )

    finger_distance = distance_between_points(
        thumb_point,
        index_point,
    )

    hand_size = distance_between_points(
        wrist_point,
        middle_finger_base,
    )

    if hand_size <= 0:
        return minimum_hand_distance

    return finger_distance / hand_size


# reads the current Windows system volume
def get_windows_volume() -> float:
    device = AudioUtilities.GetSpeakers()
    volume = device.EndpointVolume

    return float(
        volume.GetMasterVolumeLevelScalar() * 100
    )


# reads whether the Windows system volume is muted
def get_windows_mute() -> bool:
    device = AudioUtilities.GetSpeakers()
    volume = device.EndpointVolume

    return bool(volume.GetMute())


# sets whether the Windows system volume is muted
def set_windows_mute(muted: bool) -> None:
    device = AudioUtilities.GetSpeakers()
    volume = device.EndpointVolume

    volume.SetMute(
        1 if muted else 0,
        None,
    )


# sets the volume using nircmd (values between 0 and 65535)
def set_windows_volume(volume_percentage: float) -> None:
    volume_percentage = clamp(volume_percentage, 0, 100)
    volume_nircmd = round((volume_percentage / 100) * 65535)

    subprocess.Popen(
        [
            str(path_nircmd),
            "setsysvolume",
            str(volume_nircmd),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )


# draws a vertical bar representing the volume percentage on the frame
def draw_volume_bar(
    frame: np.ndarray,
    volume_percent: float,
    muted: bool,
) -> None:
    bar_left = 40
    bar_right = 70
    bar_top = 100
    bar_bottom = 400

    filled_top = int(
        np.interp(
            volume_percent,
            [0, 100],
            [bar_bottom, bar_top],
        )
    )

    cv2.rectangle(
        frame,
        (bar_left, bar_top),
        (bar_right, bar_bottom),
        (255, 255, 255),
        2,
    )

    cv2.rectangle(
        frame,
        (bar_left, filled_top),
        (bar_right, bar_bottom),
        color,
        cv2.FILLED,
    )

    if muted:
        volume_text = "MUTED"
    else:
        volume_text = f"{round(volume_percent)}%"

    cv2.putText(
        frame,
        volume_text,
        (25, 440),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )


# main app

def main() -> None:
    if not path_nircmd.exists():
        raise FileNotFoundError(
            f"NirCmd not found in: {path_nircmd}\n"
            "Place the nircmd.exe file inside the tools folder please!"
        )

    if not path_hand_landmarker.exists():
        raise FileNotFoundError(
            f"Hand landmarker model not found in: {path_hand_landmarker}\n"
            "Place the hand_landmarker.task file inside the models folder please!"
        )

    camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)

    if not camera.isOpened():
        raise RuntimeError(
            "It was not possible to open the webcam :("
        )

    # set the camera resolution to 1280x720 (common resolution)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # read the current Windows volume before detecting a hand
    try:
        smooth_volume = get_windows_volume()
    except Exception as error:
        print(
            f"It was not possible to read the current Windows volume: {error}"
        )
        smooth_volume = 0.0

    # read the current Windows mute state
    try:
        muted = get_windows_mute()
    except Exception as error:
        print(
            f"It was not possible to read the current Windows mute state: {error}"
        )
        muted = False

    last_volume_update = 0.0
    start_time = time.perf_counter()

    pinch_start_time = None
    mute_triggered = False

    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(path_hand_landmarker)
        ),
        running_mode=RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.65,
        min_hand_presence_confidence=0.65,
        min_tracking_confidence=0.65,
    )

    try:
        with HandLandmarker.create_from_options(options) as landmarker:
            while True:
                success, frame = camera.read()

                if not success:
                    print(
                        "It was not possible to get a frame from the webcam :("
                    )
                    break

                # flip the frame horizontally for a mirror effect (looks better)
                frame = cv2.flip(frame, 1)

                frame_height, frame_width, _ = frame.shape

                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB,
                )

                mediapipe_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame,
                )

                timestamp_ms = int(
                    (time.perf_counter() - start_time) * 1000
                )

                results = landmarker.detect_for_video(
                    mediapipe_image,
                    timestamp_ms,
                )

                current_time = time.perf_counter()

                if results.hand_landmarks:
                    hand_landmarks = results.hand_landmarks[0]

                    thumb_landmark = hand_landmarks[4]
                    index_landmark = hand_landmarks[8]

                    thumb_point = (
                        int(thumb_landmark.x * frame_width),
                        int(thumb_landmark.y * frame_height),
                    )

                    index_point = (
                        int(index_landmark.x * frame_width),
                        int(index_landmark.y * frame_height),
                    )

                    finger_distance = normalized_hand_distance(
                        hand_landmarks
                    )

                    target_volume = distance_to_volume(
                        finger_distance
                    )

                    if finger_distance <= pinch_mute_distance:
                        if pinch_start_time is None:
                            pinch_start_time = current_time

                        pinch_duration = (
                            current_time - pinch_start_time
                        )

                        if (
                            pinch_duration >= pinch_hold_time
                            and not mute_triggered
                        ):
                            try:
                                set_windows_mute(True)
                                muted = True
                            except Exception as error:
                                print(
                                    f"It was not possible to mute Windows: {error}"
                                )

                            mute_triggered = True

                    else:
                        pinch_start_time = None

                        if finger_distance >= pinch_release_distance:
                            mute_triggered = False

                            if muted:
                                try:
                                    set_windows_mute(False)
                                    muted = False
                                except Exception as error:
                                    print(
                                        f"It was not possible to unmute Windows: {error}"
                                    )

                    if not muted:
                        # exponential filter to reduce oscillations
                        smooth_volume += (
                            target_volume - smooth_volume
                        ) * smoothing_factor

                        if (
                            current_time - last_volume_update
                            >= volume_update_interval
                        ):
                            set_windows_volume(smooth_volume)
                            last_volume_update = current_time

                    cv2.circle(
                        frame,
                        thumb_point,
                        12,
                        color,
                        cv2.FILLED,
                    )

                    cv2.circle(
                        frame,
                        index_point,
                        12,
                        color,
                        cv2.FILLED,
                    )

                    cv2.line(
                        frame,
                        thumb_point,
                        index_point,
                        color,
                        3,
                    )

                    midpoint = (
                        (thumb_point[0] + index_point[0]) // 2,
                        (thumb_point[1] + index_point[1]) // 2,
                    )

                    cv2.circle(
                        frame,
                        midpoint,
                        8,
                        (255, 255, 255),
                        cv2.FILLED,
                    )

                else:
                    pinch_start_time = None
                    mute_triggered = False

                draw_volume_bar(
                    frame,
                    smooth_volume,
                    muted,
                )

                cv2.putText(
                    frame,
                    "Q / ESC: Quit",
                    (frame_width - 140, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )

                cv2.imshow(
                    "Volume Control",
                    frame,
                )

                key = cv2.waitKey(1) & 0xFF

                if (
                    key == ord("q")
                    or key == ord("Q")
                    or key == 27
                ):
                    break

                if cv2.getWindowProperty(
                    "Volume Control",
                    cv2.WND_PROP_VISIBLE,
                ) < 1:
                    break

    # ensure that the camera is "released" and all windows are closed when the program ends
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()