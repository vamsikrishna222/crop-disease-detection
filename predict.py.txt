import cv2
import joblib
from disease_info import disease_info

# Load trained model
model = joblib.load("crop_disease_model.pkl")


def predict_disease(image_path):

    # Read image
    image = cv2.imread(image_path)

    if image is None:
        return {
            "prediction": "Invalid Image",
            "description": "Image could not be read.",
            "treatment": "Please upload a valid image."
        }

    # Same preprocessing used during training
    image = cv2.resize(image, (64, 64))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Convert image into feature vector
    features = image.flatten().reshape(1, -1)

    # Predict disease
    prediction = model.predict(features)[0]

    # Get disease details
    if prediction in disease_info:
        description = disease_info[prediction]["description"]
        treatment = disease_info[prediction]["treatment"]
    else:
        description = "No description available."
        treatment = "No treatment available."

    return {
        "prediction": prediction,
        "description": description,
        "treatment": treatment
    }