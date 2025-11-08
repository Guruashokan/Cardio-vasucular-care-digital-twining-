import requests

data = {
    "patient_id": "P001",
    "heart_rate": 120,
    "bp_sys": 150,
    "bp_dia": 95,
    "spo2": 90,
    "age": 70,
    "sex": 1,
    "cholesterol": 250
}

r = requests.post("http://127.0.0.1:5000/infer", json=data)
print("Status Code:", r.status_code)
print("Response JSON:")
print(r.json())
