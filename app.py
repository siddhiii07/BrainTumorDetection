import os
import tensorflow as tf
import numpy as np
from PIL import Image
import cv2
from keras.models import load_model
from flask import Flask, request, render_template
from werkzeug.utils import secure_filename


app = Flask(__name__)


model = load_model('BrainTumor10Epochs.h5')
print('Model loaded. Check http://127.0.0.1:5000/')


# def get_className(classNo):
#     if classNo==0:
#         return "No Brain Tumor"
#     elif classNo==1:
#         return "Yes Brain Tumor"

def get_className(prob):
    """
    prob: model output (0 to 1)
    """
    percentage = prob[0][0] * 100  # convert to percentage
    if prob[0][0] > 0.5:
        return f"Yes Brain Tumor ({percentage:.2f}%)"
    else:
        return f"No Brain Tumor ({percentage:.2f}%)"



# def getResult(img):
#     image=cv2.imread(img)
#     image = Image.fromarray(image, 'RGB')
#     image = image.resize((64,64))
#     image = np.array(image)
#     input_img = np.expand_dims(image, axis=0)
#     result = model.predict(input_img)
#     return result

def getResult(img_path):
    image = cv2.imread(img_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # ensure RGB
    image = Image.fromarray(image)
    image = image.resize((64, 64))
    image = np.array(image) / 255.0  # normalize
    input_img = np.expand_dims(image, axis=0)
    result = model.predict(input_img)
    return result



@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

# @app.route('/predict', methods=['GET', 'POST'])
# def upload():
#     if request.method == 'POST':
#         f = request.files['file']
#         basepath = os.path.dirname(__file__)
#         file_path = os.path.join(
#             basepath, 'uploads', secure_filename(f.filename))
#         f.save(file_path)
#         value=getResult(file_path)
#         result=get_className(value)
#         return result
#     return None

@app.route('/predict', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        f = request.files['file']
        basepath = os.path.dirname(__file__)
        
        # create uploads folder if it doesn't exist
        upload_folder = os.path.join(basepath, 'uploads')
        if not os.path.exists(upload_folder):
            os.makedirs(upload_folder)
        
        file_path = os.path.join(upload_folder, secure_filename(f.filename))
        f.save(file_path)

        value = getResult(file_path)
        result = get_className(value)
        return result  # e.g., "Yes Brain Tumor (87.34%)"
    return None


if __name__ == '__main__':
    app.run(debug=True)






