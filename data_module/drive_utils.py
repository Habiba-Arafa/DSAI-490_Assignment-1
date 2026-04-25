import os
import subprocess
import sys

def download_file_from_drive(file_id, destination):
    """Download a file from Google Drive using gdown."""
    try:
        import gdown
        url = f"https://drive.google.com/uc?id={file_id}"
        gdown.download(url, destination, quiet=False)
        return True
    except ImportError:
        print("gdown not installed. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "gdown"])
        import gdown
        url = f"https://drive.google.com/uc?id={file_id}"
        gdown.download(url, destination, quiet=False)
        return True