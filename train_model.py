import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle
import json
from datetime import datetime
import os

# Garantir que o diretório 'models' exista
os.makedirs('models', exist_ok=True)

print("="*80)
print("SISTEMA DE PREDIÇÃO DE PROBABILIDADE DE CRIMES - TREINAMENTO ESTREITO")
print("APENAS: CIDADE, BAIRRO, MÊS, DIA SEMANA, HORA.")
print("="*80)
print()

# --- [1/6] Carregar dados e Engenharia de Features (Apenas Requeridas) ---
print("[1/6] Carregando dados e aplicando Engenharia de Features nas 5 variáveis")
df = pd.read_csv('crimes_pe.csv')

# Conversão de tipos e limpeza básica nas colunas USADAS
df['mes'] = pd.to_numeric(df['mes'], errors='coerce')
df = df.dropna(subset=['bairro', 'cidade', 'dia_semana', 'mes']) 

# 1. Preparar Hora e Mês para Codificação Cíclica
# Extrair a hora (número inteiro 0-23)
df['hora_num'] = df['hora'].str.split(':').str[0].astype(int)

# 2. Codificação Cíclica para Mês (1-12) e Hora (0-23)
# Isso trata o tempo como um ciclo (dezembro vizinho de janeiro, 23h vizinho de 0h).
# Codificação da HORA (Ciclo de 24)
df['hora_sin'] = np.sin(2 * np.pi * df['hora_num'] / 24)
df['hora_cos'] = np.cos(2 * np.pi * df['hora_num'] / 24)

# Codificação do MÊS (Ciclo de 12)
df['mes_sin'] = np.sin(2 * np.pi * df['mes'] / 12)
df['mes_cos'] = np.cos(2 * np.pi * df['mes'] / 12)

# 3. Label Encoding (para features de alta cardinalidade: Cidade e Bairro)
encoders = {}
for feature in ['cidade', 'bairro']:
    encoders[feature] = LabelEncoder()
    # Fit e Transform em todos os dados para capturar todas as categorias
    df[f'{feature}_encoded'] = encoders[feature].fit_transform(df[feature])

# Encoder para tipo de crime (Target)
target = 'tipo_crime'
encoders[target] = LabelEncoder()
df[f'{target}_encoded'] = encoders[target].fit_transform(df[target])

print(f"✓ Total de registros após limpeza: {len(df)}")
print()

# --- [2/6] Criando X e y e Pré-processador (Pipeline) ---
print("[2/6] Criando pré-processador e definindo features...")

# X é composto por todas as features de entrada que o modelo usará
X = df[['cidade_encoded', 'bairro_encoded', 'dia_semana', 
        'mes_sin', 'mes_cos', 'hora_sin', 'hora_cos']]
y = df['tipo_crime_encoded']

# Pré-processamento: One-Hot Encoding (OHE) para DIA_SEMANA
# O ColumnTransformer aplica a transformação apenas na coluna 'dia_semana'
preprocessor = ColumnTransformer(
    transformers=[
        ('onehot', 
         OneHotEncoder(handle_unknown='ignore', sparse_output=False), 
         ['dia_semana']) 
    ],
    remainder='passthrough' # Mantém todas as outras colunas (já codificadas)
)

print(f"✓ Features de entrada (Variáveis criadas): {list(X.columns)}")
print()

# --- [3/6] Dividir em treino e teste ---
print("[3/6] Dividindo dados em treino (80%) e teste (20%)...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"✓ Treino: {len(X_train)} registros")
print()

# --- [4/6] Treinamento do Modelo (Random Forest) ---
print("[4/6] Treinando Random Forest (Melhor Desempenho Comum)...")

# Utilizando Random Forest pela robustez e boa performance em classificação multiclasse
modelo = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)

# Criar Pipeline: Pré-processamento (OHE) -> Modelo
pipeline_completa = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', modelo)])

inicio = datetime.now()
pipeline_completa.fit(X_train, y_train)
tempo_treino = (datetime.now() - inicio).total_seconds()

# Predições e Métricas
y_pred = pipeline_completa.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"  ✓ Acurácia do Modelo: {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"  ✓ Tempo de treino: {tempo_treino:.2f}s")
print()

# --- [5/6] Relatório detalhado ---
print("[5/6] Relatório detalhado na base de teste:")
print()
print(classification_report(y_test, y_pred, zero_division=0, target_names=encoders['tipo_crime'].classes_))
print()

# --- [6/6] Salvamento de Artefatos (ESTRITO) ---
print("[6/6] Salvando pipeline completa e encoders (Sem coordenadas)...")

# 1. Salvar a Pipeline Completa
with open('models/pipeline_completa.pkl', 'wb') as f:
    pickle.dump(pipeline_completa, f)
print("✓ Pipeline salva em: models/pipeline_completa.pkl")

# 2. Salvar Encoders
with open('models/encoders.pkl', 'wb') as f:
    pickle.dump(encoders, f)
print("✓ Encoders salvos em: models/encoders.pkl")

# 3. Salvar informações do modelo
model_info = {
    'modelo_nome': 'Random Forest Classifier',
    'accuracy': accuracy,
    'features_usadas': ['cidade', 'bairro', 'mes', 'dia_semana', 'hora'], # As features que o usuário deve fornecer
    'tipos_crime': encoders['tipo_crime'].classes_.tolist(),
    'cidades': encoders['cidade'].classes_.tolist(),
    'bairros': encoders['bairro'].classes_.tolist(),
    'data_treino': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
}
with open('models/model_info.json', 'w', encoding='utf-8') as f:
    json.dump(model_info, f, ensure_ascii=False, indent=2)
print("✓ Informações do modelo salvas em: models/model_info.json")

print()
print("="*80)
print("TREINAMENTO E SALVAMENTO DE ARTEFATOS CONCLUÍDOS COM FOCO ESTRITO!")
print("="*80)