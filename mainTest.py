import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # 0=all logs, 1=INFO, 2=WARNING, 3=ERROR

import cv2
from tensorflow.keras.models
import load_model
from PIL import Image
import numpy as np
import os

# Optional: Hide TensorFlow logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Load trained model
model = load_model('BrainTumor10Epochs.h5')

# Load the test image
image_path = r'D:\deepLearningProject\Brain_tumor_detection_system\datasets\pred\pred3.jpg'
image = cv2.imread(image_path)

# Check if image is loaded properly
if image is None:
    print("❌ Error: Image not found at", image_path)
    exit()

# Convert and resize
img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
img = img.resize((64, 64))

# Convert to array and normalize
img_array = np.array(img) / 255.0  # normalize pixel values
input_img = np.expand_dims(img_array, axis=0)

# Predict
result = model.predict(input_img)
print("Raw model output:", result)

# Interpret result (assuming binary classification)
if result[0][0] > 0.5:
    label = "Tumor Detected"
else:
    label = "No Tumor"

print("Prediction:", label)

# Optional: Display the image with prediction label
cv2.putText(image, label, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0) if label == "No Tumor" else (0, 0, 255), 2)
cv2.imshow("Brain Tumor Detection Result", image)
#cv2.waitKey(0)
cv2.waitKey(3000)  # waits 3 seconds (3000 ms)
cv2.destroyAllWindows()











# import cv2
# from keras.models import load_model
# from PIL import Image
# import numpy as np

# model=load_model('BrainTumor10Epochs.h5')

# image = cv2.imread('D:\deepLearningProject\Brain_tumor_detection_system\datasets\pred\pred0.jpg')

# img = Image.fromarray(image)

# img = img.resize((64, 64))


# img = np.array(img)

# input_img = np.expand_dims(img, axis=0)

# result = model.predict(input_img)
# print(result)


