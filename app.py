
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import io
import base64

app = Flask(__name__)

model = load_model("best_waste_model.keras")
class_names = ["PET", "carton", "glass"]


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    image_data = None

    if request.method == "POST":
        image_file = request.files.get("image")

        if image_file and image_file.filename:
            try:
                image_bytes = image_file.read()

                # Convert uploaded image to Base64 for display
                image_data = base64.b64encode(
                    image_bytes
                ).decode("utf-8")

                # Process image for prediction
                image = Image.open(
                    io.BytesIO(image_bytes)
                ).convert("RGB")

                image = image.resize((224, 224))
                image_array = np.array(
                    image, dtype=np.float32
                )
                image_array = np.expand_dims(
                    image_array, axis=0
                )

                # Predict waste category
                predictions = model.predict(
                    image_array, verbose=0
                )
                predicted_index = int(
                    np.argmax(predictions[0])
                )

                result = class_names[predicted_index]

            except Exception as e:
                result = f"Image processing failed: {e}"
                image_data = None

    return render_template(
        "index.html",
        result=result,
        image_data=image_data
    )


if __name__ == "__main__":
    app.run(debug=True)
