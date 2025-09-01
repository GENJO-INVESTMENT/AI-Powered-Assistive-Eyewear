import sys

import numpy as np

import system_configs.settings as settings
from src.controller import Controller


# Ensuring the project roost is in the Python path for imports to work
project_root = settings.ROOT_DIR


if project_root not in sys.path:
    sys.path.insert(0, project_root)


def main():
    """
    The main entry point of the AI-Powered Assistive Eyewear application.
    Initializes the Controller and starts its main loop.
    """
    print("Starting AI-Powered Assistive Eyewear application...")
    # Initialize the main application controller
    app_controller = Controller()

    # Start the controller's main execution loop
    # This loop will manage all interactions and background processes
    app_controller.run()

    print("AI-Powered Assistive Eyewear application stopped.")

if __name__ == "__main__":
    main()
