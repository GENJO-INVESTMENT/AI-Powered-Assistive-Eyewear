import cv2
import torch
import ultralytics
from ultralytics import YOLO
import numpy as np
import time
import os
from collections import deque, Counter

from system_configs import settings

config = settings.currency_detector_settings


class CurrencyDetector:
    """
    Detects Ugandan Shilling coins from a live camera feed using a YOLO model.
    Implements detection smoothing to provide a more stable total amount.
    """

    def __init__(
            self,
            model_path = config.get('model_path', None),
            camera_index = config.get('camera_index', None),
            confidence_threshold = config.get('confidence_threshold', None),
            buffer_size = config.get('buffer_size', None),
            stable_frames_required = config.get('stable_frames_required', None)
    ):
        """
        Initializes the CurrencyDetector.

        Args:
            model_path (str): Path to the trained YOLO model (e.g., 'coins_e40_best.pt').
            camera_index (int): Index of the camera to use (e.g., 0 for default, 1 for external).
            confidence_threshold (float): Minimum confidence to consider a detection valid.
            buffer_size (int): Number of recent frames to store for detection smoothing.
            stable_frames_required (int): Number of times a specific coin count needs to appear
                                          in the buffer to be considered 'stable'.
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"YOLO model not found at: {model_path}")


        # Note: C:\Users\USER\AppData\Local\Programs\Python\Python313\.venv\Lib\site-packages\ultralytics\nn
        # had to add the kwarg weights_only in torch.load() on line 634 in the file above
        # return torch.load(file, map_location="cpu", weights_only=False), ...
        # This prevented some error
        self.model = YOLO(model_path)
        self.cap = cv2.VideoCapture(camera_index)

        if not self.cap.isOpened():
            print(
                f"CurrencyDetector Error: Could not open camera at index {camera_index}. Please check if the camera is connected and available.")
            self.cap = None  # Mark as not opened
        else:
            print(f"CurrencyDetector: Camera at index {camera_index} opened successfully.")
            # Set camera resolution (optional, adjust as needed)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self.confidence_threshold = confidence_threshold

        # Mapping YOLO class IDs to UGX values for coins
        self.class_to_value_map = {
            0: 100,  # 100 Uganda Shillings coin
            1: 200,  # 200 Uganda Shillings coin
            2: 500,  # 500 Uganda Shillings coin
            3: 1000  # 1000 Uganda Shillings coin
        }

        # Buffer for detection smoothing
        self.buffer_size = buffer_size
        self.stable_frames_required = stable_frames_required
        # Deque to store counts for each coin type for the last 'buffer_size' frames
        # Example: deque({100: 2, 500: 1}, {100: 1}, ...)
        self.detection_buffer = deque(maxlen=self.buffer_size)

        print(f"CurrencyDetector initialized with model: {model_path}")

    def _process_frame(self, frame):
        """
        Runs YOLO inference on a single frame and returns detected coin counts.

        Args:
            frame (np.array): A single image frame from OpenCV.

        Returns:
            dict: A dictionary where keys are coin values (e.g., 100) and values are their counts.
                  Example: {100: 2, 500: 1}
        """
        results = self.model(frame, verbose=False)  # Run YOLO inference

        current_frame_counts = Counter()
        for r in results:  # Iterate over detection results for the frame
            for box in r.boxes:  # Iterate over each detected bounding box
                conf = box.conf.item()  # Confidence score
                cls = int(box.cls.item())  # Class ID

                if conf >= self.confidence_threshold:
                    ugx_value = self.class_to_value_map.get(cls)
                    if ugx_value is not None:
                        current_frame_counts[ugx_value] += 1

        return current_frame_counts

    def _get_stable_total_from_buffer(self):
        """
        Analyzes the detection buffer to determine a stable total amount.
        This uses a simple voting mechanism: a coin type's count is considered stable
        if it appears consistently for 'stable_frames_required' frames in the buffer.
        """
        if not self.detection_buffer:
            return 0  # No detections yet

        # Aggregate all counts from the buffer
        aggregated_counts_per_frame = list(self.detection_buffer)

        # Determine the most common total count for each coin denomination
        stable_coin_counts = {}
        for ugx_value in self.class_to_value_map.values():
            # Count how many times a specific coin count appeared in the buffer
            # e.g., if 100 UGX was detected 2 times in frame 1, 2 times in frame 2, etc.

            counts_for_this_coin = [frame_counts.get(ugx_value, 0) for frame_counts in aggregated_counts_per_frame]

            if counts_for_this_coin:
                # Find the most common count for this coin in the buffer
                most_common_count, frequency = Counter(counts_for_this_coin).most_common(1)[0]

                # If this most common count appeared frequently enough, consider it stable
                if frequency >= self.stable_frames_required:
                    stable_coin_counts[ugx_value] = most_common_count
                else:
                    stable_coin_counts[ugx_value] = 0  # Not stable enough, assume 0 for this coin
            else:
                stable_coin_counts[ugx_value] = 0

        total_amount = sum(ugx_value * count for ugx_value, count in stable_coin_counts.items())
        return total_amount

    def count_money_from_camera(self, duration_seconds=3):
        """
        Captures frames from the camera for a specified duration, detects coins,
        and returns a stable total amount.

        Args:
            duration_seconds (int): How long (in seconds) to capture frames for detection.

        Returns:
            str: The total detected amount formatted as "XXX Uganda Shillings",
                 or "No money detected" if no camera or no stable detections.
        """
        if self.cap is None or not self.cap.isOpened():
            return "Camera not available."

        print(f"CurrencyDetector: Starting money counting for {duration_seconds} seconds...")
        self.detection_buffer.clear()  # Clear buffer for a new detection session

        start_time = time.time()
        while (time.time() - start_time) < duration_seconds:
            ret, frame = self.cap.read()
            cv2.imshow('Frame', frame)
            cv2.waitKey(1)
            if not ret:
                print("CurrencyDetector: Failed to grab frame from camera. Exiting detection loop.")
                break

            # Process the frame and add its detections to the buffer
            frame_counts = self._process_frame(frame)
            self.detection_buffer.append(frame_counts)

            # Optional: Display frame with detections for debugging (requires a GUI)
            # You might remove this for embedded deployment
            # img_with_boxes = self.model(frame, verbose=False, save=False, conf=self.confidence_threshold)[0].plot()
            # cv2.imshow('Currency Detection (Live)', img_with_boxes)
            # if cv2.waitKey(1) & 0xFF == ord('q'):
            #     break

            time.sleep(0.05)  # Small delay to control frame rate

        # After capturing for the duration, get the stable total
        total_ugx = self._get_stable_total_from_buffer()

        # Optional: Close the debugging window if opened
        # cv2.destroyAllWindows()

        if total_ugx > 0:
            return f"{total_ugx:,} Uganda Shillings"
        else:
            return "No money detected."

    def release_camera(self):
        """Releases the camera capture object."""
        if self.cap and self.cap.isOpened():
            self.cap.release()
            print("CurrencyDetector: Camera released.")


# Example Usage (for testing this file independently)
if __name__ == "__main__":
    # IMPORTANT: Adjust this path to your actual model location
    # Assumes 'yolo_models' is in the project root, or specify absolute path
    script_dir = os.path.dirname(__file__)
    project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))
    yolo_model_path = os.path.join(project_root, 'models', 'yolo_models', 'currency', 'coins_e40_best.pt')

    detector = None
    try:
        detector = CurrencyDetector(model_path=yolo_model_path, camera_index=0)  # Use your camera index
        if detector.cap and detector.cap.isOpened():
            # Let's count money for 5 seconds
            result = detector.count_money_from_camera(duration_seconds=20)
            print(f"\nDetected Total: {result}")
        else:
            print("Camera could not be opened for independent testing.")
    except FileNotFoundError as e:
        print(f"Error: {e}")
    except Exception as e:
        print(f"An unexpected error occurred during independent testing: {e}")
    finally:
        if detector:
            detector.release_camera()

