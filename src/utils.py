from pathlib import Path
import inspect
import datetime
import logging


# logger
def set_logger(name):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    return logging.getLogger(name)


def find_project_root(project_name: str = None) -> Path:
    """
    Finds the project's root folder's absolute path by traversing upwards
    from the calling script's location.

    This function determines the "current file" as the Python script
    that calls `find_project_root()`. It then walks up the directory tree
    from that script's location.

    Args:
        project_name (str, optional): The exact name of the project's root folder.
                                       If provided, the function will prioritize
                                       finding a directory with this name.
                                       Defaults to None.

    If `project_name` is provided, the function first attempts to find a parent
    directory matching that name. If found, it returns that directory.

    If `project_name` is not provided, or if a matching directory is not found,
    the function then looks for common project markers (in order of preference):
    - '.git' > 'pyproject.toml' > 'setup.py' > 'requirements.txt' > '.project_root' >
     'README.md'

    If no such markers are found after checking all parent directories up to
    the file system root (or if `project_name` was given but not found),
    the function falls back to returning the directory of the script that
    initially called this function.

    Returns:
        Path: An `pathlib.Path` object representing the absolute path to
              the identified project's root folder.
    """
    # Use inspect to get the file path of the script that called this function.
    # inspect.stack()[1].filename gives the filename of the immediate caller.
    caller_file_path = inspect.stack()[1].filename

    # Resolve the path to handle symlinks and get the absolute path,
    # then get its parent directory (where the calling file resides).
    current_path = Path(caller_file_path).resolve().parent

    # Define a list of common files or directories that typically mark a project root.
    project_markers = [
        '.git',
        'pyproject.toml',
        'setup.py',
        'requirements.txt',
        '.project_root',
        'README.md',
    ]

    # Iterate through the current directory and all its parent directories
    for directory in [current_path] + list(current_path.parents):
        if project_name and directory.name == project_name:
            return directory

        # 2. If project_name is not provided or not matched, fall back to markers
        #    This block is also reached if project_name was given but not found
        if not project_name or (project_name and directory.name != project_name):
            for marker in project_markers:
                if (directory / marker).exists():
                    return directory

    return current_path


# basic utility functions, user-facing tools
class UtilityFunctions:
    """
    A collection of utility functions that can be called as tools by the LLM.
    """
    @staticmethod
    def tell_time(timezone=None):
        """
        Returns the current local time in a user-friendly format.
        Args:
            timezone (str, optional): An optional timezone string (e.g., 'America/New_York').
                                      Currently, this mock implementation only returns local time.
        """
        # In a real application, you'd use a library like 'pytz' or 'zoneinfo'
        # to handle timezones. For this mock, we'll just return local time.
        if timezone:
            print(f"UtilityFunctions: (Ignoring timezone '{timezone}' for now, returning local time).")
        current_time = datetime.datetime.now().strftime("%I:%M %p on %A, %B %d, %Y")
        return f"The current local time is {current_time}."

    # @staticmethod
    # def money_counter():
    #     """
    #     Simulates counting money using a camera/sensor.
    #     For now, returns a fixed mock amount in UGX.
    #     """
    #     print("UtilityFunctions: Simulating money counting...")
    #     mock_amount = 25000 # Example: 25,000 Ugandan Shillings
    #     return f"{mock_amount:,.0f} Uganda Shillings" # Format with comma for thousands
    #
    # # Add other utility functions here as needed
    # # def get_date(self):
    # #     return f"Today's date is {datetime.date.today().strftime('%A, %B %d, %Y')}."
