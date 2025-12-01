import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import pickle
import json
from datetime import datetime

print("="*80)
print("SISTEMA DE PREDIÇÃO DE PROBABILIDADE DE CRIMES - PERNAMBUCO (OTIMIZADO)")
print("="*80)
print()

# --- [1/7] Carregar dados e Engenharia de Features ---
print("[1/7] Carregando dados e aplicando Engenharia de Features...")
df = pd.read_csv('crimes_pe.csv')

# Conversão e Limpeza Essencial de Coordenadas
df['latitude'] = pd.to_numeric(df['latitude'], errors='coerce')
df['longitude'] = pd.to_numeric(df['longitude'], errors='coerce')
df = df.dropna(subset=['latitude', 'longitude', 'bairro', 'cidade'])

# 1. Extrair hora (apenas a parte numérica)
df['hora_num'] = df['hora'].str.split(':').str[0].astype(int)

# 2. Codificação Cíclica para Hora, Dia do Mês e Mês 🔄
# Representa o tempo de forma contínua e cíclica (ex: 23h é vizinha de 0h)

# Codificação da HORA (Ciclo de 24)
df['hora_sin'] = np.sin(2 * np.pi * df['hora_num'] / 24)
df['hora_cos'] = np.cos(2 * np.pi * df['hora_num'] / 24)

# Codificação do MÊS (Ciclo de 12)
df['mes_sin'] = np.sin(2 * np.pi * df['mes'] / 12)
df['mes_cos'] = np.cos(2 * np.pi * df['mes'] / 12)

# Codificação do DIA (Ciclo de 31)
df['dia_sin'] = np.sin(2 * np.pi * df['dia'] / 31)
df['dia_cos'] = np.cos(2 * np.pi * df['dia'] / 31)


# 3. Label Encoding (para features de alta cardinalidade e o Target)
encoders = {}
features_cat_label = ['cidade', 'bairro']
features_cat_ohe = ['dia_semana']
features_num_cyclic = ['hora_sin', 'hora_cos', 'mes_sin', 'mes_cos', 'dia_sin', 'dia_cos']
features_num_geo = ['latitude', 'longitude']

# Aplicar Label Encoding para Cidade e Bairro (Valores ordinais para algoritmos baseados em árvore)
for feature in features_cat_label:
    encoders[feature] = LabelEncoder()
    df[f'{feature}_encoded'] = encoders[feature].fit_transform(df[feature])

# Encoder para tipo de crime (target)
target = 'tipo_crime'
encoders[target] = LabelEncoder()
df[f'{target}_encoded'] = encoders[target].fit_transform(df[target])

print(f"✓ Total de registros após limpeza: {len(df)}")
print(f"✓ Cidades únicas: {len(encoders['cidade'].classes_)}")
print(f"✓ Bairros únicos: {len(encoders['bairro'].classes_)}")
print(f"✓ Tipos de crime: {len(encoders['tipo_crime'].classes_)}")
print()

# --- [2/7] Criando X e y e Pré-processador (Pipeline) ---
print("[2/7] Criando pré-processador e definindo features...")

# Features que a Pipeline usará (Input para a Pipeline)
final_features = [
    'cidade_encoded', 'bairro_encoded', # Label Encoded (já são numéricas)
    'dia_semana',                       # Categórica para OHE
] + features_num_cyclic + features_num_geo # Numéricas (cíclicas + lat/long)

X = df[final_features]
y = df['tipo_crime_encoded']

# Pré-processamento: One-Hot Encoding para DIA_SEMANA
preprocessor = ColumnTransformer(
    transformers=[
        ('onehot', 
         OneHotEncoder(handle_unknown='ignore', sparse_output=False), 
         ['dia_semana']) # Aplica OHE apenas na coluna 'dia_semana'
    ],
    remainder='passthrough' # Mantém todas as outras colunas (já codificadas e numéricas)
)

print(f"✓ Shape de X: {X.shape}")
print(f"✓ Shape de y: {y.shape}")
print()

# --- [3/7] Dividir em treino e teste ---
print("[3/7] Dividindo dados em treino (80%) e teste (20%)...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"✓ Treino: {len(X_train)} registros")
print(f"✓ Teste: {len(X_test)} registros")
print()

# --- [4/7] Treinamento Otimizado com Pipeline ---
print("[4/7] Treinando múltiplos modelos via Pipeline...")

# Hiperparâmetros ajustados para buscar melhor performance.
# NOTA DE MUDANÇA: Gradient Boosting teve n_estimators reduzido de 200 para 100 e max_depth de 5 para 3
# para diminuir o tempo de treinamento.
modelos = {
    'Random Forest': RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42),
    'Logistic Regression': LogisticRegression(max_iter=2000, random_state=42, multi_class='multinomial', solver='lbfgs')
}

resultados = {}

for nome, modelo in modelos.items():
    print(f"Treinando {nome}...")
    inicio = datetime.now()
    
    # Criar Pipeline: Pré-processamento (OHE) -> Modelo
    pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', modelo)])
    
    pipeline.fit(X_train, y_train)
    
    tempo_treino = (datetime.now() - inicio).total_seconds()
    
    # Predições e Métricas
    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    resultados[nome] = {
        'modelo': pipeline,
        'accuracy': accuracy,
        'tempo_treino': tempo_treino,
        'y_pred': y_pred
    }
    
    print(f"  ✓ Acurácia: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  ✓ Tempo de treino: {tempo_treino:.2f}s")
    print()

# --- [5/7] Comparação e Seleção do Melhor Modelo ---
print("[5/7] Comparação de Modelos:")
print("="*80)
print(f"{'Modelo':<25} {'Acurácia':<15} {'Tempo (s)':<15}")
print("-"*80)

for nome, resultado in resultados.items():
    print(f"{nome:<25} {resultado['accuracy']:.4f} ({resultado['accuracy']*100:.2f}%)     {resultado['tempo_treino']:.2f}s")

print("="*80)

# Selecionar melhor modelo
melhor_modelo_nome = max(resultados, key=lambda x: resultados[x]['accuracy'])
melhor_pipeline = resultados[melhor_modelo_nome]['modelo']
melhor_accuracy = resultados[melhor_modelo_nome]['accuracy']

print(f"\n🏆 MELHOR MODELO: {melhor_modelo_nome}")
print(f"  Acurácia: {melhor_accuracy:.4f} ({melhor_accuracy*100:.2f}%)")
print()

# --- [6/7] Relatório detalhado do melhor modelo ---
print("[6/7] Relatório detalhado do melhor modelo:")
print()
print("Classification Report:")
print("-"*80)
y_pred_melhor = resultados[melhor_modelo_nome]['y_pred']
print(classification_report(y_test, y_pred_melhor, target_names=encoders['tipo_crime'].classes_))
print()

# --- [7/7] Salvamento de Artefatos ---
print("[7/7] Salvando pipeline completa, encoders e mapa de coordenadas...")

# 1. Salvar a Pipeline Completa
# NOTA: O modelo principal (o classificador treinado junto com o pré-processador) é salvo
# como 'pipeline_completa.pkl', e não como 'modelo.pkl' (versão anterior),
# pois salvar a Pipeline garante que a codificação do dia da semana (OHE) seja aplicada corretamente durante a previsão.
with open('models/pipeline_completa.pkl', 'wb') as f:
    pickle.dump(melhor_pipeline, f)
print("✓ Pipeline salva em: models/pipeline_completa.pkl")

# 2. Salvar Encoders
with open('models/encoders.pkl', 'wb') as f:
    pickle.dump(encoders, f)
print("✓ Encoders salvos em: models/encoders.pkl")

# 3. Calcular e Salvar o Mapa de Coordenadas Médias (Para uso no Backend/API)
# Isso permite que o usuário filtre por cidade/bairro sem fornecer Lat/Long.
print("\nGerando Mapa de Coordenadas Médias...")
coordenadas_medias = df.groupby(['cidade', 'bairro'])[['latitude', 'longitude']].mean().reset_index()
mapa_coordenadas = coordenadas_medias.set_index(['cidade', 'bairro']).to_dict(orient='index')

with open('models/mapa_coordenadas.json', 'w', encoding='utf-8') as f:
    json.dump(mapa_coordenadas, f, ensure_ascii=False, indent=2)
print("✓ Mapa de coordenadas médias salvo em: models/mapa_coordenadas.json")


# 4. Salvar informações do modelo
model_info = {
    'modelo_nome': melhor_modelo_nome,
    'accuracy': melhor_accuracy,
    'features_usadas': final_features,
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
print("TREINAMENTO E SALVAMENTO DE ARTEFATOS CONCLUÍDOS!")
print("="*80)
print()

# --- EXEMPLO DE PREDIÇÃO DE PROBABILIDADES (SIMULANDO O BACKEND) ---
print("EXEMPLO DE PREDIÇÃO DE PROBABILIDADES (Usando Mapa de Coordenadas):")
print("-"*80)

# Criar exemplo de entrada (como se o usuário estivesse na página)
exemplo = {
    'cidade': 'Recife',
    'bairro': 'Boa Viagem',
    'dia': 15,          # Dia do mês (1 a 31)
    'hora': 22,         # Hora (0 a 23)
    'mes': 6,           # Mês (1 a 12)
    'dia_semana': 'Sexta-feira',
}

print(f"Entrada do Usuário: {exemplo}")

# 1. Obter Lat/Long média do mapa (Ação do Backend!)
try:
    coords = mapa_coordenadas[exemplo['cidade']][exemplo['bairro']]
    lat_media = coords['latitude']
    long_media = coords['longitude']
    print(f"  -> Coordenadas médias encontradas: Lat {lat_media:.4f}, Long {long_media:.4f}")
except KeyError:
    print("ERRO: Cidade/Bairro não encontrado no mapa de coordenadas.")
    # Usar valores padrão ou levantar erro. Para o exemplo, vamos assumir que encontrou.
    lat_media, long_media = -8.05, -34.88 # Fallback

# 2. Pré-processar a entrada do usuário (Igual ao treino)
cidade_enc = encoders['cidade'].transform([exemplo['cidade']])[0]
bairro_enc = encoders['bairro'].transform([exemplo['bairro']])[0]

hora_sin = np.sin(2 * np.pi * exemplo['hora'] / 24)
hora_cos = np.cos(2 * np.pi * exemplo['hora'] / 24)
mes_sin = np.sin(2 * np.pi * exemplo['mes'] / 12)
mes_cos = np.cos(2 * np.pi * exemplo['mes'] / 12)
dia_sin = np.sin(2 * np.pi * exemplo['dia'] / 31)
dia_cos = np.cos(2 * np.pi * exemplo['dia'] / 31)

# 3. Montar o DataFrame de entrada (EXATAMENTE com as colunas do treino)
X_exemplo = pd.DataFrame({
    'cidade_encoded': [cidade_enc],
    'bairro_encoded': [bairro_enc],
    'dia_semana': [exemplo['dia_semana']],
    'hora_sin': [hora_sin],
    'hora_cos': [hora_cos],
    'mes_sin': [mes_sin],
    'mes_cos': [mes_cos],
    'dia_sin': [dia_sin],
    'dia_cos': [dia_cos],
    'latitude': [lat_media],      # Usando a média
    'longitude': [long_media],    # Usando a média
})

# 4. Obter probabilidades usando a Pipeline Completa
probabilidades = melhor_pipeline.predict_proba(X_exemplo)[0]

# 5. Criar ranking de probabilidades
crimes_probs = list(zip(encoders['tipo_crime'].classes_, probabilidades))
crimes_probs_sorted = sorted(crimes_probs, key=lambda x: x[1], reverse=True)

print("\nProbabilidades por tipo de crime (Resultado para a página):")
for crime, prob in crimes_probs_sorted:
    print(f"  {crime:<30} {prob:.4f} ({prob*100:.2f}%)")

print()
print("="*80)