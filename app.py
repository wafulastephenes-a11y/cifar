import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

#get classnames
class_names=['airplane','automobile','bird','cat','deer','dog', 'frog','horse','ship','truck']

model_path='cifar.keras'

#error handling
if not os.path.exists(model_path):
    st.error('Model not found')
    st.stop()

#load model to streamlit
model=tf.keras.models.load_model(model_path)

st.title('CIFAR Image Classifier')
st.write('Upload an image and the model will predit its class')

uploaded_file = st.file_uploader('Choose an image',type=['jpg','jpeg','png','avif'])

if uploaded_file:
    original_image=Image.open(uploaded_file)
    st.image(original_image, caption='Uploaded Image', use_container_width=True)

    img_resized=original_image.resize((32,32))
    img_array=np.array(img_resized)/255.0
    img_array=np.expand_dims(img_array,axis=0)

    prediction=model.predict(img_array)
    predicted_class=class_names[np.argmax(prediction)]

    st.success(f'Predicted Class, {predicted_class}')

