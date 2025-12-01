import os
import pickle
import json
import pandas as pd
import numpy as np
from flask import Flask, render_template_string, request, jsonify

# Define o caminho base
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# ==============================================================================
# 1. CARREGAR ARTEFATOS
# ==============================================================================

pipeline = None
encoders = None
model_info = {}
is_model_loaded = False 

try:
    # Cria os caminhos completos
    pipeline_path = os.path.join(MODELS_DIR, 'pipeline_completa.pkl')
    encoders_path = os.path.join(MODELS_DIR, 'encoders.pkl')
    info_path = os.path.join(MODELS_DIR, 'model_info.json')

    # Carrega a pipeline completa (pré-processador + modelo)
    with open(pipeline_path, 'rb') as f:
        pipeline = pickle.load(f)

    # Carrega os encoders
    with open(encoders_path, 'rb') as f:
        encoders = pickle.load(f)
    
    # Carrega as informações do modelo
    with open(info_path, 'r', encoding='utf-8') as f:
        model_info = json.load(f)
        
    is_model_loaded = True
    print("Sucesso: Pipeline e Encoders carregados. Modelo pronto para uso.")
    
except FileNotFoundError as e:
    print(f"ERRO: Arquivo não encontrado - {e}. Execute 'crime_prediction_estrito.py' primeiro para gerar os artefatos.")
    
except Exception as e:
    print(f"ERRO ao carregar o modelo: {e}")

# ==============================================================================
# 2. FUNÇÕES AUXILIARES
# ==============================================================================

def preprocess_input_data(data):
    """
    Aplica as transformações de Label Encoding e Codificação Cíclica
    nas 5 variáveis de entrada.
    """
    df_input = pd.DataFrame([data])

    # 1. Label Encoding para Cidade e Bairro
    # O Label Encoder é 'fitted' no script de treinamento. Aqui, usamos apenas 'transform'.
    
    # Acessar classes de encoders para mapear corretamente (evitar KeyError)
    cidade_le = encoders['cidade']
    bairro_le = encoders['bairro']

    # Verificação robusta para valores desconhecidos
    def safe_transform(le, value):
        try:
            return le.transform([value])[0]
        except ValueError:
            # Retorna o Label mais comum (ou 0), pois o modelo pode ter sido treinado
            # para ignorar classes desconhecidas ou esta é a melhor aproximação.
            # O ideal é que o modelo lide com 'handle_unknown' no OHE, mas aqui
            # estamos lidando com Label Encoding. Vamos usar um valor default, como 0.
            return 0 
    
    df_input['cidade_encoded'] = safe_transform(cidade_le, df_input['cidade'][0])
    df_input['bairro_encoded'] = safe_transform(bairro_le, df_input['bairro'][0])

    # 2. Codificação Cíclica para Mês e Hora
    hora_num = int(data['hora'].split(':')[0])
    mes_num = int(data['mes'])

    df_input['mes_sin'] = np.sin(2 * np.pi * mes_num / 12)
    df_input['mes_cos'] = np.cos(2 * np.pi * mes_num / 12)
    df_input['hora_sin'] = np.sin(2 * np.pi * hora_num / 24)
    df_input['hora_cos'] = np.cos(2 * np.pi * hora_num / 24)

    # 3. Colunas para a Pipeline (na ordem correta)
    X_final = df_input[[
        'cidade_encoded', 'bairro_encoded', 'dia_semana', 
        'mes_sin', 'mes_cos', 'hora_sin', 'hora_cos'
    ]]
    
    return X_final

# ==============================================================================
# 3. FLASK APP
# ==============================================================================
app = Flask(__name__)

# Rota principal - carrega o HTML
@app.route('/')
def index():
    if not is_model_loaded:
        error_msg = "ERRO: O modelo não foi carregado. Execute 'crime_prediction_estrito.py' para treinar e salvar os artefatos antes de rodar o servidor."
        return render_template_string(f"<h1>{error_msg}</h1>"), 500

    # Passa as listas de cidades, bairros e crimes para preencher o formulário no frontend
    data = {
        'cidades': sorted(model_info.get('cidades', [])),
        # A lista de bairros será filtrada por JS no frontend
        'bairros_unfiltered': sorted(model_info.get('bairros', [])), 
        'tipos_crime': model_info.get('tipos_crime', []),
    }
    
    # O template HTML é grande, será carregado do arquivo
    try:
        with open(os.path.join(BASE_DIR, 'index.html'), 'r', encoding='utf-8') as f:
            html_template = f.read()
        
        # Injeta os dados do modelo no script JS do HTML
        js_data = f"<script>const MODEL_DATA = {json.dumps(data)};</script>"
        # O HTML precisa ser injetado para a lógica Flask funcionar corretamente
        return render_template_string(js_data + html_template)
    
    except FileNotFoundError:
        return render_template_string("<h1>ERRO: index.html não encontrado.</h1>"), 500


# Rota para predição via API
@app.route('/predict', methods=['POST'])
def predict():
    if not is_model_loaded:
        return jsonify({"error": "Modelo não carregado. Verifique o log do servidor."}), 500

    try:
        data = request.json
        
        # Verifica se todas as 5 chaves estão presentes
        required_keys = ['cidade', 'bairro', 'mes', 'dia_semana', 'hora']
        if not all(k in data for k in required_keys):
            return jsonify({"error": "Dados incompletos. Forneça cidade, bairro, mes, dia_semana e hora."}), 400

        # Pré-processa os dados para o formato que o modelo espera
        X_processed = preprocess_input_data(data)

        # Realiza a predição (probabilidades)
        probabilities = pipeline.predict_proba(X_processed)[0]

        # Mapeia as probabilidades de volta para os nomes dos crimes
        crime_encoder = encoders['tipo_crime']
        crime_names = crime_encoder.classes_
        
        # Cria uma lista de resultados (nome do crime e probabilidade)
        results = []
        for name, prob in zip(crime_names, probabilities):
            results.append({
                "crime": name,
                "probabilidade": float(prob)
            })

        # Ordena por probabilidade decrescente
        results.sort(key=lambda x: x['probabilidade'], reverse=True)
        
        # Formato de saída
        response = {
            "sucesso": True,
            "predicao": results
        }
        
        return jsonify(response)

    except Exception as e:
        print(f"Erro na predição: {e}")
        return jsonify({"error": f"Erro interno ao processar a predição: {e}"}), 500

if __name__ == '__main__':
    # Flask precisa ser rodado desta forma para ser executável no ambiente
    print("\nIniciando o Servidor Flask. Acesse o IP/Porta exibido abaixo no seu navegador.")
    print("O servidor precisa da pipeline 'pipeline_completa.pkl' e 'encoders.pkl' para rodar.")
    app.run(debug=True, host='0.0.0.0', port=5000)