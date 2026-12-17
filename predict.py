import joblib
import pandas as pd

composition_model = joblib.load("models/composition_model.pkl")
processing_model = joblib.load("models/processing_model.pkl")
features = joblib.load("models/features.pkl")

composition = {
    "C": 0.205,
    "Mn": 0.55,
    "Si": 0.25,
    "Mo": 0.525,
    "S": 0.04,
    "P": 0.035
}

sample = {element: composition.get(element, 0)
          for element in features}

sample["Fe"] = 100 - sum(sample.values())

input_data = pd.DataFrame([sample], columns=features)

print("Input composition:")
print(input_data)

prediction = composition_model.predict(input_data)[0]

print("\nComposition-only prediction:")
print(f"Yield Strength: {prediction[0]:.2f} MPa")
print(f"Tensile Strength: {prediction[1]:.2f} MPa")


input_data["Cluster label"] = (
    "Carburized – quenched (oil) – "
    "wear-resistant surface steel (variant)"
)

prediction = processing_model.predict(input_data)[0]

print("\nProcessing-aware prediction:")
print(f"Yield Strength: {prediction[0]:.2f} MPa")
print(f"Tensile Strength: {prediction[1]:.2f} MPa")