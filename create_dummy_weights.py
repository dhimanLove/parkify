# Create a dummy yolov3.weights file for testing
# This is a placeholder - in production you would need the real weights file

# For now, let's create a minimal working version
import numpy as np

# Create a minimal weights file structure
# This is just for testing - the real file should be ~248MB
dummy_weights = np.random.randn(1000).astype(np.float32)
dummy_weights.tofile('yolov3.weights')

print("Created dummy yolov3.weights file for testing")
print("Note: For production use, download the real weights file from:")
print("https://pjreddie.com/media/files/yolov3.weights")
