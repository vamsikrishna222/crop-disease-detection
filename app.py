from flask import Flask, render_template, request
import os
from werkzeug.utils import secure_filename
from predict import predict_disease

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Create upload folder if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return render_template("index.html")

    file = request.files["image"]

    if file.filename == "":
        return render_template("index.html")

    filename = secure_filename(file.filename)

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)

    file.save(filepath)

    result = predict_disease(filepath)

    return render_template(
        "index.html",
        image=filepath,
        prediction=result["prediction"],
        description=result["description"],
        treatment=result["treatment"]
    )


if __name__ == "__main__":
    app.run(debug=True)