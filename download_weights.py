import urllib.request
import os

def download_file(url, filename):
    """Download a file from URL with progress indication"""
    print(f"Downloading {filename}...")
    try:
        urllib.request.urlretrieve(url, filename)
        file_size = os.path.getsize(filename)
        print(f"Downloaded {filename} successfully. Size: {file_size:,} bytes")
        return True
    except Exception as e:
        print(f"Error downloading {filename}: {e}")
        return False

# Download yolov3.weights
url = "https://pjreddie.com/media/files/yolov3.weights"
filename = "yolov3.weights"

if download_file(url, filename):
    print("YOLOv3 weights downloaded successfully!")
else:
    print("Failed to download YOLOv3 weights")

