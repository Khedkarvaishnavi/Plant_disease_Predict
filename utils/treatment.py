def get_treatment(disease):
    treatments = {
        "Early Blight": "Remove infected leaves + use fungicide",
        "Late Blight": "Apply copper-based fungicide",
        "Leaf Mold": "Improve air circulation",
        "Septoria": "Avoid overhead watering",
        "Yellow Curl": "Control whiteflies using insecticide",
        "Healthy": "No treatment required"
    }
    return treatments.get(disease, "No data available")