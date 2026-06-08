import streamlit as st
from model_helper import predict

st.title("Car Damage Detection")

uploaded_file  = st.file_uploader("Upload the file", type = ['jpg', 'png', 'jpeg'])
if uploaded_file:
    image_path = "temp_file.png"
    with open(image_path, "wb") as file:
        file.write(uploaded_file.getbuffer())
        st.image(uploaded_file, caption = "Uploaded File", use_container_width = True)
        pred = predict(image_path)
        st.info(f"Predicted Class is : {pred}")