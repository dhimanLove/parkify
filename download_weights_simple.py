import requests
import os

def download_file_simple(url, filename):
    """Download a file with simple progress indication"""
    print(f"Downloading {filename} from {url}...")
    
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        downloaded = 0
        
        with open(filename, 'wb') as file:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    file.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        percent = (downloaded / total_size) * 100
                        print(f"\rProgress: {percent:.1f}% ({downloaded:,}/{total_size:,} bytes)", end='', flush=True)
        
        print()  # New line after progress
        file_size = os.path.getsize(filename)
        print(f"Downloaded {filename} successfully. Size: {file_size:,} bytes")
        
        if file_size < 1000000:  # Less than 1MB indicates an error
            print("Warning: File size seems too small. This might be an error page.")
            return False
        return True
        
    except Exception as e:
        print(f"Error downloading {filename}: {e}")
        return False

# Try multiple sources for yolov3.weights
urls = [
    "https://pjreddie.com/media/files/yolov3.weights",
    "https://github.com/pjreddie/darknet/releases/download/yolov3/yolov3.weights"
]

filename = "yolov3.weights"
success = False

for url in urls:
    print(f"\nTrying URL: {url}")
    if download_file_simple(url, filename):
        success = True
        break
    else:
        if os.path.exists(filename):
            os.remove(filename)

if not success:
    print("Failed to download YOLOv3 weights from all sources.")
    print("You may need to download it manually from: https://pjreddie.com/media/files/yolov3.weights")
else:
    print("YOLOv3 weights downloaded successfully!")
