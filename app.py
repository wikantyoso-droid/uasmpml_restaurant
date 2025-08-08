from flask import Flask, request, jsonify
import pickle
import pandas as pd

# Load model dan encoder
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
ohe = pickle.load(open("ohe.pkl", "rb"))
ordinal_enc = pickle.load(open("ordinal_enc.pkl", "rb"))

app = Flask(__name__)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    # Ambil input
    price = data['Price']
    category = data['MenuCategory']

    # Transformasi kategori
    category_encoded = ohe.transform([[category]])
    category_df = pd.DataFrame(category_encoded, columns=ohe.get_feature_names_out(['MenuCategory']))

    # Gabungkan fitur
    X_input = pd.concat([pd.DataFrame([[price]], columns=['Price']), category_df], axis=1)
    X_input[['Price']] = scaler.transform(X_input[['Price']])

    # Prediksi
    prediction = model.predict(X_input)
    label = ordinal_enc.inverse_transform([[prediction[0]]])[0][0]

    return jsonify({'Predicted Profitability': label})

if __name__ == '__main__':
    app.run(debug=True)
