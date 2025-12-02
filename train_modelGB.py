import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
# NOVAS IMPORTAÇÕES para o Balanceamento
from imblearn.pipeline import Pipeline as ImbPipeline 
# MUDANÇA: Importando SMOTEENN (combinação de oversampling e undersampling)
from imblearn.combine import SMOTEENN 
# MUDANÇA: Substituindo RandomForest por XGBoost
from xgboost import XGBClassifier 
from sklearn.metrics import accuracy_score, classification_report
import pickle
import json
from datetime import datetime
import os

# Garantir que o diretório 'models' exista
os.makedirs('models', exist_ok=True)

print("="*80)
print("SISTEMA DE PREDIÇÃO DE PROBABILIDADE DE CRIMES - TREINAMENTO BALANCEADO (SMOTE) COM COORDENADAS")
print("AGORA INCLUI: CIDADE, BAIRRO, MÊS, DIA SEMANA, HORA, LATITUDE e LONGITUDE.")
print("="*80)
print(">>> ATENÇÃO: É NECESSÁRIO INSTALAR O XGBOOST: 'pip install xgboost' <<<")
print("="*80)
print()

# --- [1/6] Carregar dados e Engenharia de Features ---
print("[1/6] Carregando dados e aplicando Engenharia de Features...")
try:
    df = pd.read_csv('crimes_pe.csv')
except FileNotFoundError:
    print("ERRO: O arquivo 'crimes_pe.csv' não foi encontrado. Não é possível rodar o treinamento.")
    exit()

# Conversão e Limpeza Essencial de Coordenadas
df['mes'] = pd.to_numeric(df['mes'], errors='coerce')
df['latitude'] = pd.to_numeric(df['latitude'], errors='coerce')
df['longitude'] = pd.to_numeric(df['longitude'], errors='coerce')

# Incluindo 'latitude' e 'longitude' na limpeza (CRUCIAL!)
df = df.dropna(subset=['bairro', 'cidade', 'dia_semana', 'mes', 'hora', 'tipo_crime', 'latitude', 'longitude']) 

# 1. Preparar Hora e Mês para Codificação Cíclica
# Extrair a hora (número inteiro 0-23)
df['hora_num'] = df['hora'].astype(str).str.split(':').str[0].astype(int, errors='ignore')
df = df.dropna(subset=['hora_num']) # Remove se a conversão falhou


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
    df[f'{feature}_encoded'] = encoders[feature].fit_transform(df[feature].astype(str).str.strip())
    # Atualiza classes para garantir que a lista esteja correta para salvamento
    encoders[feature].classes_ = np.array(list(set(df[feature].astype(str).str.strip())))


# Encoder para tipo de crime (Target)
target = 'tipo_crime'
encoders[target] = LabelEncoder()
df[f'{target}_encoded'] = encoders[target].fit_transform(df[target])

print(f"✓ Total de registros após limpeza: {len(df)}")
print()

# --- [2/6] Criando X e y e Pré-processador (Pipeline) ---
print("[2/6] Criando pré-processador e definindo features...")

# X agora inclui latitude e longitude, as features mais importantes!
X = df[['cidade_encoded', 'bairro_encoded', 'dia_semana', 
        'mes_sin', 'mes_cos', 'hora_sin', 'hora_cos', 
        'latitude', 'longitude']] 
y = df['tipo_crime_encoded']

# Pré-processamento: One-Hot Encoding (OHE) para DIA_SEMANA
# O ColumnTransformer aplica a transformação apenas na coluna 'dia_semana'
preprocessor = ColumnTransformer(
    transformers=[
        ('onehot', 
         OneHotEncoder(handle_unknown='ignore', sparse_output=False), 
         ['dia_semana']) 
    ],
    remainder='passthrough' # Mantém todas as outras colunas (já codificadas e as novas Lat/Lon)
)

print(f"✓ Features de entrada (Variáveis criadas): {list(X.columns)}")
print()

# --- [3/6] Dividir em treino e teste ---
print("[3/6] Dividindo dados em treino (80%) e teste (20%)...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"✓ Treino: {len(X_train)} registros")
print()

# --- [4/6] Treinamento do Modelo (XGBoost) COM SMOTEENN ---
# Trocando para XGBoost para melhor lidar com a complexidade do problema e o desbalanceamento.
print("[4/6] Treinando XGBoost com SMOTEENN (Híbrido) para balanceamento...")

# Inicializa o SMOTEENN (Usa oversampling + undersampling para limpar o ruído)
smote_sampler = SMOTEENN(random_state=42, n_jobs=-1) 

# Utilizando XGBoost (AUMENTANDO PROFUNDIDADE E REDUZINDO PESO MÍNIMO DA FOLHA)
modelo = XGBClassifier(
    objective='multi:softmax', 
    num_class=len(encoders[target].classes_), # Número de classes
    n_estimators=300, 
    max_depth=15, # Aumentado de 10 para 15 para maior complexidade
    learning_rate=0.1,
    min_child_weight=0.5, # Reduzido de 1 para 0.5 para ser mais sensível a classes raras
    use_label_encoder=False, 
    eval_metric='mlogloss',  
    random_state=42, 
    n_jobs=-1 
)

# Criar ImbPipeline: Pré-processamento (OHE) -> SMOTEENN -> Modelo
pipeline_completa = ImbPipeline(steps=[
    ('preprocessor', preprocessor), 
    ('smoteenn', smote_sampler), 
    ('classifier', modelo)
])

inicio = datetime.now()
pipeline_completa.fit(X_train, y_train)
tempo_treino = (datetime.now() - inicio).total_seconds()

# Predições e Métricas
y_pred = pipeline_completa.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"  ✓ Acurácia do Modelo (Foco no Recall/F1-Score): {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"  ✓ Tempo de treino: {tempo_treino:.2f}s")
print()

# --- [5/6] Relatório detalhado ---
print("[5/6] Relatório detalhado na base de teste:")
print("CLASSIFICATION REPORT (VERIFIQUE RECALL E F1-SCORE)")
print("-"*80)
print(classification_report(y_test, y_pred, target_names=encoders['tipo_crime'].classes_))
print()

# --- [6/6] Salvamento de Artefatos ---
print("[6/6] Salvando pipeline completa (com SMOTE) e encoders...")

# 1. Salvar a Pipeline Completa
with open('models/pipeline_completa_balanceada_geo.pkl', 'wb') as f: 
    pickle.dump(pipeline_completa, f)
print("✓ Pipeline salva em: models/pipeline_completa_balanceada_geo.pkl")

# 2. Salvar Encoders
with open('models/encoders.pkl', 'wb') as f:
    pickle.dump(encoders, f)
print("✓ Encoders salvos em: models/encoders.pkl")

# 3. Salvar informações do modelo
model_info = {
    'modelo_nome': 'XGBoost Classifier (SMOTEENN) c/ Geo', 
    'accuracy': accuracy,
    'balanceamento': 'SMOTEENN (Híbrido)', 
    'features_usadas': ['cidade', 'bairro', 'mes', 'dia_semana', 'hora', 'latitude', 'longitude'], 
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
print("TREINAMENTO COM COORDENADAS E BALANCEAMENTO HÍBRIDO (SMOTEENN) CONCLUÍDO!")
print("AGORA UTILIZANDO XGBOOST COM PARAMETRIZAÇÃO FINO! Aguardando o novo resultado!")
print("="*80)