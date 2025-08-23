# src/app_tools.py
# This file serves as the central interface for all tool functions that the LLM can call.

# Import individual tool-specific classes/modules here
import os
from src.utils import UtilityFunctions
from src.detectors.currency_detector import CurrencyDetector  # Import the new CurrencyDetector
from system_configs.settings import COINS_MODEL_PATH


class AppTools:
    """
    A central registry and interface for all application-specific tools
    that can be invoked by the LLM. This class aggregates instances of
    different tool modules and exposes their functionalities under a
    unified interface.
    """

    def __init__(self):
        # Instantiate each major tool category/module here
        self.utility_functions = UtilityFunctions()

        # --- Initialize CurrencyDetector ---
        yolo_model_path = str(COINS_MODEL_PATH)

        # You can adjust camera_index (0 for default, 1 for DroidCam usually) and other params here
        self.currency_detector = CurrencyDetector(model_path=yolo_model_path, camera_index=0)
        # -----------------------------------

        print("AppTools initialized with available tool modules.")

    # --- Utility Tools ---
    def get_current_time(self, timezone=None):
        """
        Retrieves the current time, delegating to UtilityFunctions.
        (Matches the LLM tool definition name: 'get_current_time')
        """
        print(f"AppTools: Calling UtilityFunctions.tell_time with timezone={timezone}")
        return self.utility_functions.tell_time(timezone)

    def money_counter(self):
        """
        Activates the actual currency detector to count money from the camera feed.
        This replaces the mock money counting.
        (Matches the LLM tool definition name: 'money_counter')
        """
        print("AppTools: Activating CurrencyDetector for money counting...")
        # Call the real money counting function from the CurrencyDetector
        return self.currency_detector.count_money_from_camera(duration_seconds=20)

    # --- Resource Management ---
    def release_resources(self):
        """
        Releases any resources held by the tools, such as camera objects.
        This should be called when the application is shutting down.
        """
        print("AppTools: Releasing resources...")
        if self.currency_detector:
            self.currency_detector.release_camera()

