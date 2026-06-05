"""Miscellenous helper functions"""

import logging 
import json 
import os 

def check_file_exists(filepath: str) -> bool:
    """
    Checks if the file exists at the given filepath.

    Parameters:
        filepath (str): The path to the file.

    Returns:
        bool: True if the file exists, False otherwise.
    """
    return os.path.isfile(filepath)


def check_file_exist_no_ext(filepath: str, filename: str, verbose: bool = False) -> bool:
    """
    Check if a file exists in a given path without the extension"""
    files = os.listdir(filepath)

    # Initialize a list to hold matching files
    matching_files = [file for file in files if file.startswith(filename)]

    # Check if any matching files exist
    if matching_files:
        if verbose: 
            print(f"Found {len(matching_files)} matching files in directory: {filepath}")
        # Print all matching files
        for file in matching_files:
            if verbose:
                print(f"{file}")
        return True

    return False


def check_and_create_directory(path: str, verbose: bool = True):
    if not os.path.exists(path):
        os.makedirs(path)
        if verbose:
            print(f"Directory created: {path}")
    else:
        if verbose:
            print(f"Directory already exists: {path}")


def directory_exists(path: str) -> bool:
    """
    Check if a directory exists at the given path
    """
    return os.path.isdir(path)


def file_exist_in_path(filepath: str, filename: str) -> bool:
    """
    Check if a file exists in a given path
    """
    return check_file_exists(os.path.join(filepath, filename)) 


def concat_path(filepath: str, filename: str) -> str:
    """
    Concatenate a filepath and filename to create a full path
    """
    filepath = os.path.join(filepath, filename)
    return filepath
    

def strip_extension(filename: str) -> str:
    """
    Strip the extension from a filename

    Ex: 'file.txt' -> 'file'
    """

    return os.path.splitext(filename)[0]


def get_filename_from_path(filepath: str) -> str:
    """
    Get the filename from a full path
    """

    return os.path.basename(filepath)


def delete_files_with_prefix(filepath: str, prefix: str, verbose: bool = True):
    """
    Delete all files in a directory that starts with the prefix
    """
    files = os.listdir(filepath)

    # Iterate over each file in the directory
    for file in files:
        # Check if the file starts with the given prefix
        if file.startswith(prefix):
            # Create the full file path
            file_path = os.path.join(filepath, file)

            # Check if it's a file (and not a directory) before deleting
            if os.path.isfile(file_path):
                os.remove(file_path)
                if verbose: 
                    print(f"Deleted: {file_path}")


def setup_logger(name: str, level=logging.INFO):
    """
    Set up a logger with the specified name and level.

    Args:
        name (str): The name of the logger.
        level (int): The logging level (default is logging.WARNING).

    Returns:
        logger (logging.Logger): Configured logger object.
    """
    # Create a logger object with the given name
    logger = logging.getLogger(name)
    # Set the logger's level
    logger.setLevel(level)

    # Create a console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)

    # Create a formatter for the handler
    formatter = logging.Formatter('%(name)s - %(levelname)s: %(message)s')
    # Attach the formatter to the handler
    console_handler.setFormatter(formatter)
    # Add the handler to the logger (to avoid duplicate handlers, clear first)
    if not logger.hasHandlers():
        logger.addHandler(console_handler)
    
    return logger


def save_dict_as_json(file, savepath: str, verbose=False):
    """
    Save a dictionary as a JSON file at the specified path
    """
    if '.json' not in savepath:
        savepath += '.json'

    with open(savepath, 'w') as f:
        json.dump(file, f, indent=4)

    if verbose:
        print(f"Saved at: {savepath}")


def load_json(filepath: str):
    """     
    Load a dictionary from a JSON file
    """
    try: 
        with open(filepath, 'r') as f:
            return json.load(f)
    except: 
        raise ValueError(f"Could not load file at {filepath}.")


if __name__ == '__main__':
    logger = setup_logger(__name__)
    logger.info("Logger setup complete!")