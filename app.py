from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import joblib
import numpy as np

app = Flask(__name__)
CORS(app)  # allow frontend to access APIs

# Load ML model
model = joblib.load("wait_time_model.pkl")

# In-memory storage
doctors = [
    {"id": 1, "name": "Dr. John Smith", "specialty": "Cardiologist", "avg_consult_time": 20},
    {"id": 2, "name": "Dr. Emily Brown", "specialty": "Dermatologist", "avg_consult_time": 15},
    {"id": 3, "name": "Dr. David Lee", "specialty": "General Physician", "avg_consult_time": 10}
]

patients = []       # will store patient info
appointments = []   # will store appointment info

# Home page
@app.route("/")
def home():
    return render_template("index.html", doctors=doctors)

# Recommend doctor based on symptoms
@app.route("/recommend", methods=["POST"])
def recommend_doctor():
    symptoms = request.form["symptoms"].lower()
    if "chest" in symptoms or "heart" in symptoms:
        doctor = next(d for d in doctors if d["specialty"] == "Cardiologist")
    elif "skin" in symptoms or "rash" in symptoms:
        doctor = next(d for d in doctors if d["specialty"] == "Dermatologist")
    else:
        doctor = next(d for d in doctors if d["specialty"] == "General Physician")
    return render_template("doctor.html", doctor=doctor)

# Predict wait time
@app.route("/predict", methods=["POST"])
def predict_wait():
    num_patients = int(request.form["num_patients"])
    avg_consult = int(request.form["avg_consult_time"])
    features = np.array([[num_patients, avg_consult]])
    wait = model.predict(features)[0]
    return f"<h2>Estimated Wait Time: {round(wait,2)} minutes</h2>"

# Book appointment
@app.route("/book", methods=["POST"])
def book_appointment():
    name = request.form["name"]
    age = int(request.form["age"])
    symptoms = request.form["symptoms"]
    doctor_id = int(request.form["doctor_id"])
    scheduled_time = request.form["scheduled_time"]

    # Find doctor
    doctor = next((d for d in doctors if d["id"] == doctor_id), None)
    if not doctor:
        return "Invalid doctor ID"

    # Add patient
    patient_id = len(patients) + 1
    patients.append({"id": patient_id, "name": name, "age": age, "symptoms": symptoms})

    # Add appointment
    appointment_id = len(appointments) + 1
    appointments.append({
        "id": appointment_id,
        "patient_id": patient_id,
        "doctor_id": doctor_id,
        "scheduled_time": scheduled_time,
        "status": "Scheduled"
    })

    return f"""
        <h2>Appointment Booked!</h2>
        <p>Patient: {name}</p>
        <p>Age: {age}</p>
        <p>Symptoms: {symptoms}</p>
        <p>Doctor: {doctor['name']}</p>
        <p>Scheduled Time: {scheduled_time}</p>
        <p>Status: Scheduled</p>
    """


if __name__ == "__main__":
    app.run(debug=True, port=5000)
