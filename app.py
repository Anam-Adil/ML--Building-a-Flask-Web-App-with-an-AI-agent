
from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import joblib

# Create Flask application
app = Flask(__name__)

# Load the trained model from Lab 11
model = joblib.load("House_Price_Model.pkl")

# Load the cleaned dataset
df = pd.read_csv("House_Price_Cleaned.csv")

# Get the exact features used during model training
FEATURES = list(model.feature_names_in_)

# Numeric input features
NUMERIC_FEATURES = [
    "Area",
    "Bedrooms",
    "Bathrooms",
    "Floors",
    "YearBuilt"
]

# Categorical input features
CATEGORICAL_FEATURES = [
    "Location",
    "Condition",
    "Garage"
]

# Get dropdown options from model feature names
CATEGORIES = {}

for feature in CATEGORICAL_FEATURES:

    prefix = feature + "_"

    CATEGORIES[feature] = [
        column[len(prefix):]
        for column in FEATURES
        if column.startswith(prefix)
    ]


# Home page route
@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    error = None

    # Check whether the user submitted the form
    if request.method == "POST":

        try:

            input_data = {}

            # Get and validate numeric values
            for feature in NUMERIC_FEATURES:

                value = float(request.form[feature])

                if not np.isfinite(value) or value <= 0:
                    raise ValueError(
                        feature + " must be greater than zero."
                    )

                input_data[feature] = value

            # Get categorical values
            for feature in CATEGORICAL_FEATURES:

                selected_value = request.form[feature]

                if selected_value not in CATEGORIES[feature]:
                    raise ValueError(
                        "Invalid " + feature + " selected."
                    )

                # Set all category columns to zero
                for column in FEATURES:

                    if column.startswith(feature + "_"):
                        input_data[column] = 0

                # Set the selected category to one
                selected_column = feature + "_" + selected_value

                input_data[selected_column] = 1

            # Convert input into a DataFrame
            input_df = pd.DataFrame([input_data])

            # Keep the same feature order as model training
            input_df = input_df.reindex(
                columns=FEATURES,
                fill_value=0
            )

            # Predict house price
            result = model.predict(input_df)[0]

            prediction = float(result)

        except (ValueError, TypeError, KeyError) as e:

            error = "Invalid input: " + str(e)

        except Exception:

            error = "Something went wrong. Please check your inputs."

    # Display webpage
    return render_template(
        "index.html",
        prediction=prediction,
        error=error,
        categories=CATEGORIES
    )


# Run application
if __name__ == "__main__":

    app.run(debug=False, port=5000)
