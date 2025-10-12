# This file serves as the central interface for all tool functions that the LLM can call.

# Import individual tool-specific classes/modules here
from src.utils import UtilityFunctions
from src.core.detectors.currency_detector import CurrencyDetector  # CurrencyDetector Tool
from src.core.detectors.vision import VisionTools  # Vision Tools
from system_configs import settings


class AppTools:
    """
    A central registry and interface for all application-specific tools
    that can be invoked by the LLM. This class aggregates instances of
    different tool modules and exposes their functionalities under a
    unified interface.
    """

    def __init__(self):
        # Instantiating each major tool category/module
        self.utility_functions = UtilityFunctions()

        # --- Initialize Tool Modules ---
        self.currency_detector = CurrencyDetector()
        self.vision_tools = VisionTools(use_gpu=settings.GPU_AVAILABLE) # <-- use gpu if available
        # -------------------------------

        print("AppTools initialized with available tool modules.")

    # --- Utility Tools ---
    def get_current_time(self, timezone=None):
        """
        Retrieves the current time, delegating to UtilityFunctions.
        (Matches the LLM tool definition name: 'get_current_time')
        """
        print(f"AppTools: Calling UtilityFunctions.tell_time with timezone={timezone}")
        return self.utility_functions.tell_time(timezone)

    # --- Camera Tools ---
    def money_counter(self):
        """
        Activates the actual currency detector to count money from the camera feed.
        This replaces the mock money counting.
        (Matches the LLM tool definition name: 'money_counter')
        """
        print("AppTools: Activating CurrencyDetector for money counting...")
        # Call the real money counting function from the CurrencyDetector
        return self.currency_detector.count_money_from_camera(duration_seconds=20)

    def describe_scene(self):
        """
        Captures a frame and provides a natural language description of
        recognizable objects in the camera's view.
        (Matches the LLM tool definition name: 'describe_scene')
        """
        print("AppTools: Activating VisionTools for scene description...")
        return self.vision_tools.describe_object_in_view()

    # --- Resource Management ---
    def release_resources(self):
        """
        Releases any resources held by the tools, such as camera objects.
        This should be called when the application is shutting down.
        """
        print("AppTools: Releasing resources...")
        if self.currency_detector:
            self.currency_detector.release_camera()
        if self.vision_tools:
            self.vision_tools.release_camera()


if __name__ == "__main__":
    tools = AppTools()

    def run():
        return True