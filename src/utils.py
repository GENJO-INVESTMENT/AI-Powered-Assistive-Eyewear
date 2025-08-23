from pathlib import Path
import inspect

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

