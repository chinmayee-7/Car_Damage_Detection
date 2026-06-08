from fastapi import FastAPI, File, UploadFile
from model_helper import predict

app = FastAPI()

# @app.get("/hello")
# async def hello():
#     return "Hello Chintu"


@app.post("/predict")
async def get_prediction(file: UploadFile = File(...)):
    image_bytes = await file.read()

    try:
        image_path = "temp_file.png"
        with open(image_path, "wb") as f:
            f.write(image_bytes)

        prediction = predict(image_path)
        return {"prediction": prediction}

    except Exception as e:
        return {"error": str(e)}