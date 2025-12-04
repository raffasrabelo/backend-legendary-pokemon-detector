from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np

app = Flask(__name__)
CORS(app)

# Carregar Modelo
modelo = joblib.load('pokemon_model.pkl')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    
    # Extrair dados na ordem correta que o modelo espera
    features = [
        float(data['hp']),
        float(data['attack']),
        float(data['defense']),
        float(data['sp_atk']),
        float(data['sp_def']),
        float(data['speed'])
    ]
    
    # Converter para array numpy 2D
    features_array = np.array([features])
    
    # Predição (Retorna True ou False)
    prediction = modelo.predict(features_array)[0]
    
    # Converter resultado para texto amigável
    resultado = "LENDÁRIO" if prediction else "COMUM"
    
    return jsonify({
        'is_legendary': bool(prediction),
        'resultado': resultado
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)