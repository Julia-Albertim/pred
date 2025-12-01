import pickle
import json
import pandas as pd
import numpy as np
import os
from datetime import datetime

# ==============================================================================
# 1. FUNÇÕES AUXILIARES PARA PRÉ-PROCESSAMENTO (SIMULANDO O SERVIDOR)
# ==============================================================================

def safe_transform(le, value):
    """
    Tenta aplicar Label Encoding. Retorna 0 se o valor for desconhecido, 
    garantindo que o script não quebre.
    """
    try:
        return le.transform([value])[0]
    except ValueError:
        return 0 

def preprocess_input_data(data, encoders):
    """
    Aplica as transformações de Label Encoding e Codificação Cíclica
    nas 5 variáveis de entrada para o formato que a pipeline espera.
    """
    df_input = pd.DataFrame([data])
    
    # 1. Label Encoding para Cidade e Bairro
    cidade_le = encoders['cidade']
    bairro_le = encoders['bairro']

    df_input['cidade_encoded'] = safe_transform(cidade_le, df_input['cidade'][0])
    df_input['bairro_encoded'] = safe_transform(bairro_le, df_input['bairro'][0])

    # 2. Codificação Cíclica para Mês e Hora
    # Garantir que a hora seja um inteiro (0-23)
    hora_num = int(data['hora'].split(':')[0])
    mes_num = int(data['mes'])

    # Codificação Cíclica
    df_input['mes_sin'] = np.sin(2 * np.pi * mes_num / 12)
    df_input['mes_cos'] = np.cos(2 * np.pi * mes_num / 12)
    df_input['hora_sin'] = np.sin(2 * np.pi * hora_num / 24)
    df_input['hora_cos'] = np.cos(2 * np.pi * hora_num / 24)

    # 3. Colunas de entrada para a Pipeline (na ordem correta)
    X_final = df_input[[
        'cidade_encoded', 'bairro_encoded', 'dia_semana', 
        'mes_sin', 'mes_cos', 'hora_sin', 'hora_cos'
    ]]
    
    return X_final

# ==============================================================================
# 2. CARREGAMENTO DE ARTEFATOS
# ==============================================================================
MODELS_DIR = 'models'

print("="*80)
print("TESTE DE PREDIÇÃO COM MODELO SALVO")
print("="*80)

try:
    # Carrega a pipeline completa (pré-processador + modelo)
    with open(os.path.join(MODELS_DIR, 'pipeline_completa.pkl'), 'rb') as f:
        pipeline = pickle.load(f)
    print("✓ Pipeline do modelo carregada com sucesso.")

    # Carrega os encoders
    with open(os.path.join(MODELS_DIR, 'encoders.pkl'), 'rb') as f:
        encoders = pickle.load(f)
    print("✓ Encoders carregados com sucesso.")
    
    # Carrega as informações do modelo
    with open(os.path.join(MODELS_DIR, 'model_info.json'), 'r', encoding='utf-8') as f:
        model_info = json.load(f)
    print(f"✓ Informações do modelo carregadas. Modelo usado: {model_info.get('modelo_nome')}")

except FileNotFoundError as e:
    print(f"\nERRO: Arquivo não encontrado - {e}.")
    print("Por favor, execute 'crime_prediction_estrito.py' primeiro para gerar os artefatos na pasta 'models/'.")
    exit()
except Exception as e:
    print(f"\nERRO ao carregar o modelo ou encoders: {e}")
    exit()

# ==============================================================================
# 3. DADOS DE TESTE
# ==============================================================================

# Defina uma condição para teste
dados_teste = {
    'cidade': 'Recife',
    'bairro': 'Boa Viagem',
    'mes': 12, # Dezembro
    'dia_semana': 'Sexta-feira',
    'hora': '20:30' # 20h
}

print("\n--- Condição de Teste ---")
for key, value in dados_teste.items():
    print(f"{key.capitalize()}: {value}")
print("------------------------\n")


# ==============================================================================
# 4. EXECUÇÃO DA PREDIÇÃO
# ==============================================================================

try:
    # Pré-processamento
    X_processed = preprocess_input_data(dados_teste, encoders)
    print("✓ Dados de teste pré-processados.")

    # Predição de Probabilidades
    probabilities = pipeline.predict_proba(X_processed)[0]

    # Mapeia as probabilidades de volta para os nomes dos crimes
    crime_encoder = encoders['tipo_crime']
    crime_names = crime_encoder.classes_
    
    # Cria a lista de resultados
    results = []
    for name, prob in zip(crime_names, probabilities):
        results.append({
            "crime": name,
            "probabilidade": float(prob)
        })

    # Ordena por probabilidade decrescente
    results.sort(key=lambda x: x['probabilidade'], reverse=True)
    
    # ==========================================================================
    # 5. IMPRESSÃO DOS RESULTADOS
    # ==========================================================================

    print("--- Resultado da Predição (Top 5) ---")
    
    if results and results[0]['probabilidade'] > 0:
        for i, item in enumerate(results[:5]):
            print(f"[{i+1}] {item['crime']:<25} -> {item['probabilidade']*100:.2f}%")
    else:
        print("Nenhuma probabilidade de crime significativa encontrada (0%).")

    print("\n--- Fim do Teste ---\n")

except Exception as e:
    print(f"\nERRO durante a execução da predição: {e}")