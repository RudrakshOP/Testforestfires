import pickle
from flask import Flask, request, render_template
import numpy as np

application = Flask(__name__)
app = application

# Import ridge regressor and StandardScaler pickle
with open(r"C:\\Users\\Rudraksh kaushik\\OneDrive\\Desktop\\DatasciencePRactice\\Datasetsexploration\\ridge.pkl", "rb") as f:
    ridge_model = pickle.load(f)

with open(r"C:\\Users\\Rudraksh kaushik\\OneDrive\\Desktop\\DatasciencePRactice\\Datasetsexploration\\scaler.pkl", "rb") as f:
    standard_scaler = pickle.load(f)

@app.route("/")
def index():
    return render_template("home.html")

@app.route('/predictdata', methods=['GET','POST'])
def predict_datapoint():
    if request.method == "POST":
        try:
            # Collect and clean form data
            def clean_input(value):
                return float(str(value).replace(",", ".").strip())

            temperature = clean_input(request.form.get("Temperature"))
            rh = clean_input(request.form.get("RH"))
            ws = clean_input(request.form.get("Ws"))
            rain = clean_input(request.form.get("Rain"))
            ffmc = clean_input(request.form.get("FFMC"))
            dmc = clean_input(request.form.get("DMC"))
            isi = clean_input(request.form.get("ISI"))
            classes = clean_input(request.form.get("Classes"))
            region = clean_input(request.form.get("Region"))

            # Prepare input for model
            input_data = standard_scaler.transform([[temperature, rh, ws, rain, ffmc, dmc, isi, classes, region]])
            prediction = ridge_model.predict(input_data)[0]

            return render_template("home.html", result=round(prediction, 2))

        except ValueError:
            # Handle non-numeric inputs
            return render_template("home.html", result="❌ Please enter valid numeric values.")

    else:
        return render_template("home.html", result=None)

if __name__ == "__main__":
    app.run(host="0.0.0.0", debug=True)
