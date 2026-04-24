from flask import Flask,request,jsonify
import tensorflow as tf
import numpy as np
from PIL import Image
import json
import io

app = Flask(__name__)

interpreter = tf.lite.Interpreter(model_path="plant_disease_model.tflite")
interpreter.allocate_tensors()

with open("class_names.json","r") as f:
    class_names = json.load(f)

input_details  = interpreter.get_input_details()
output_details = interpreter.get_output_details()

@app.route('/')
def home():
    return jsonify({'status': 'Plant API is running!'})

@app.route('/predict',methods = ['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error':'No image uploaded'}),400
    
    file = request.files['image']
    image = Image.open(io.BytesIO(file.read())).convert('RGB')
    image = image.resize((224,224))
    image = np.array(image,dtype=np.float32)/255.0
    image = np.expand_dims(image,axis=0)

    interpreter.set_tensor(input_details[0]['index'],image)
    interpreter.invoke()
    
    output = interpreter.get_tensor(output_details[0]['index'])
    predicted_index = np.argmax(output)
    predicted_class = class_names[predicted_index]
    confidence = float(np.max(output))*100
    
    return jsonify({
        'disease':predicted_class,
        'confidence':round(confidence,2)
    })

if __name__ == '__main__':
    app.run(debug=True)
    