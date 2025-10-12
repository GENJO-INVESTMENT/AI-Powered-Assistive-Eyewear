import cv2
import threading
from ultralytics import YOLO
import platform
import os
import time
from system_configs import settings


class VisionTools:
    """
    Handles all vision-related functionalities, including object detection.
    It uses a single YOLO model instance to be efficient.
    """

    def __init__(self, use_gpu=False):
        """
        Initializes the vision tools.
        Args:
            use_gpu (bool): Whether to attempt to use a GPU for the YOLO model.
        """
        print("VisionTools: Initializing...")
        self.model = None
        self.camera = None
        self._camera_lock = threading.Lock()
        self.use_gpu = use_gpu

        try:
            # Load a pre-trained YOLOv8n model
            model_path = settings.GENERIC_YOLO_DIR

            # Use 'cpu' or 'cuda' based on the flag
            device = 'cuda:0' if self.use_gpu and platform.system() != 'Darwin' else 'cpu'
            self.model = YOLO(model_path).to(device)
            print(f"VisionTools: YOLO model loaded successfully on device: {device}")
        except Exception as e:
            print(f"VisionTools Error: Failed to load YOLO model: {e}")
            self.model = None

    def _get_camera_feed(self):
        """
        Gets a single frame from the camera.
        Handles platform-specific camera initialization.
        """
        with self._camera_lock:
            if not self.camera:
                self.camera = cv2.VideoCapture(settings.CAMERA_INDEX)
                if not self.camera.isOpened():
                    print("VisionTools Error: Could not open camera.")
                    self.camera = None
                    return None

                # Wait for camera to warm up
                time.sleep(1)

            ret, frame = self.camera.read()
            if not ret:
                print("VisionTools Error: Failed to read frame from camera.")
                return None

            return frame

    def _get_position(self, box, frame_width, frame_height):
        """
        Determines the relative position of an object in the frame.
        """
        x_center = (box.xyxy[0][0] + box.xyxy[0][2]) / 2
        y_center = (box.xyxy[0][1] + box.xyxy[0][3]) / 2

        # Define 9 regions of the frame
        pos = ""
        if y_center < frame_height / 3:
            pos += "top"
        elif y_center < 2 * frame_height / 3:
            pos += "center"
        else:
            pos += "bottom"

        if x_center < frame_width / 3:
            pos += "-left"
        elif x_center < 2 * frame_width / 3:
            pos += ""  # Center column
        else:
            pos += "-right"

        # If it's not a corner or side, it's just 'center'
        if pos == "center":
            return "in the center"

        return pos.strip("-")

    def describe_object_in_view(self):
        """
        Captures a frame from the camera, performs object detection,
        and returns a natural language description of the detected objects,
        including their relative position.
        """
        if not self.model:
            return "My vision system is not active. Please check the model files."

        print("VisionTools: Capturing frame from camera...")
        frame = self._get_camera_feed()

        if frame is None:
            return "I was unable to access the camera to see what's in view."

        frame_height, frame_width, _ = frame.shape
        print("VisionTools: Detecting objects in the frame...")

        try:
            results = self.model(frame, verbose=False)

            detected_objects = []
            if results and results[0].boxes:
                for box in results[0].boxes:
                    class_id = int(box.cls)
                    label = self.model.names[class_id]
                    confidence = float(box.conf)

                    if confidence > 0.5:  # Only consider high-confidence detections
                        position = self._get_position(box, frame_width, frame_height)
                        detected_objects.append((label, position))

            if not detected_objects:
                return "I don't see any recognizable objects in the camera's view."

            # Group objects by position for a more natural description
            positions = {}
            for label, pos in detected_objects:
                if pos not in positions:
                    positions[pos] = []
                positions[pos].append(label)

            descriptions = []
            for pos, objects in positions.items():
                unique_objects = sorted(list(set(objects)))
                if len(unique_objects) == 1:
                    descriptions.append(f"a {unique_objects[0]} {pos}")
                else:
                    obj_list = ", ".join(unique_objects[:-1])
                    descriptions.append(f"several objects, including a {obj_list} and a {unique_objects[-1]}, {pos}")

            final_description = "I see " +  " and ".join(descriptions) + "."
            return final_description.capitalize()

        except Exception as e:
            print(f"VisionTools Error: Failed to perform object detection: {e}")
            return "I encountered an error while trying to identify objects."

    def release_camera(self):
        """
        Releases the camera resource.
        """
        with self._camera_lock:
            if self.camera:
                self.camera.release()
                self.camera = None
                print("VisionTools: Camera released.")
