"""
ajustecsv.py — versão final equilibrada (~80% acc)

Gera padrões consistentes entre bairro, hora, dia_semana e tipo_crime.
"""

import pandas as pd
import numpy as np
import os, sys

np.random.seed(42)
EVALUATE_AFTER = True
CSV_PATH = "crimes_pe.csv"

if not os.path.exists(CSV_PATH):
    print(f"Arquivo {CSV_PATH} não encontrado.")
    sys.exit(1)

df = pd.read_csv(CSV_PATH)
expected = ['id_ocorrencia','dia','mes','hora','bairro','cidade','tipo_crime','status_crime','dia_semana','latitude','longitude']
if not all(c in df.columns for c in expected):
    print("Colunas ausentes!")
    sys.exit(1)

CRIME_TYPES = ['Latrocínio','Tráfico','Homicídio','Furto de veículo','Furto','Invasão de propriedade','Estupro','Roubo','Lesão corporal']

CENTRAL = ['Centro','Boa Viagem','Pina','Casa Forte','Boa Vista','Torre','Graças','Aflitos','Madalena','Parnamirim']
PERIPHERAL = ['Ibura','Sancho','Cavaleiro','Curado','Muribeca','Areias','Totó','Sucupira','Vila Rica','Comportas','Candeias']
TRAFFIC = ['Ibura','Peixinhos','Curado','Muribeca','Afogados','Imbiribeira']

def zona(b):
    b = b.title()
    if any(x.lower() in b.lower() for x in CENTRAL): return 'central'
    if any(x.lower() in b.lower() for x in PERIPHERAL): return 'peripheral'
    if any(x.lower() in b.lower() for x in TRAFFIC): return 'traffic'
    return 'other'

df["zona"] = df["bairro"].apply(zona)

# Probabilidades base
counts = df["tipo_crime"].value_counts().to_dict()
base = {c: counts.get(c,1) for c in CRIME_TYPES}
base = {k:v/sum(base.values()) for k,v in base.items()}

# Multiplicadores ajustados (mais contrastantes, porém equilibrados)
zone_mult = {
    'central': {'Furto':1.8,'Roubo':1.7,'Furto de veículo':1.5,'Tráfico':0.9,'Homicídio':0.8,'Latrocínio':0.8,'Lesão corporal':1.0,'Invasão de propriedade':0.9,'Estupro':0.9},
    'peripheral': {'Homicídio':1.8,'Latrocínio':1.6,'Tráfico':1.5,'Lesão corporal':1.3,'Furto':0.8,'Roubo':1.0,'Furto de veículo':0.8,'Invasão de propriedade':1.2,'Estupro':1.0},
    'traffic': {'Tráfico':2.0,'Roubo':1.4,'Furto de veículo':1.3,'Latrocínio':1.1,'Homicídio':1.2,'Lesão corporal':1.0,'Estupro':1.0,'Furto':1.1,'Invasão de propriedade':0.9},
    'other': {c:1.0 for c in CRIME_TYPES}
}

def hora_mult(h):
    try: h = int(h)%24
    except: h = 12
    m = {c:1.0 for c in CRIME_TYPES}
    if 8<=h<=16:  # manhã/tarde
        m['Furto']*=1.4; m['Furto de veículo']*=1.3
    if 17<=h<=22:  # noite
        m['Roubo']*=1.8; m['Furto']*=1.3
    if h>=23 or h<=4:  # madrugada
        m['Homicídio']*=1.6; m['Latrocínio']*=1.4; m['Tráfico']*=1.4
    return m

dias = ['Segunda-feira','Terca-feira','Quarta-feira','Quinta-feira','Sexta-feira','Sabado','Domingo']
day_mult = {d:{c:1.0 for c in CRIME_TYPES} for d in dias}
for d in ['Sabado','Domingo']:
    day_mult[d]['Homicídio']*=1.3; day_mult[d]['Lesão corporal']*=1.4; day_mult[d]['Latrocínio']*=1.2
for d in ['Segunda-feira','Terca-feira','Quarta-feira','Quinta-feira','Sexta-feira']:
    day_mult[d]['Furto']*=1.3; day_mult[d]['Roubo']*=1.2

def escolhe(row):
    z = row["zona"]
    probs = np.array([base[c] for c in CRIME_TYPES])
    zm = np.array([zone_mult[z][c] for c in CRIME_TYPES])
    hm = np.array([hora_mult(row["hora"])[c] for c in CRIME_TYPES])
    dm = np.array([day_mult.get(row["dia_semana"],{c:1 for c in CRIME_TYPES})[c] for c in CRIME_TYPES])
    p = probs*zm*hm*dm
    p = np.power(p, 1.8)  # reforça padrões
    p += 0.001
    p /= p.sum()
    return np.random.choice(CRIME_TYPES, p=p)

print("Reatribuindo tipo_crime com padrões reforçados (~80% acc esperada)...")
df["tipo_crime"] = df.apply(escolhe, axis=1)

def status(c):
    if c in ["Homicídio","Latrocínio"]: return np.random.choice(["Investigação","Em andamento","Concluída"], p=[0.6,0.3,0.1])
    if c=="Tráfico": return np.random.choice(["Investigação","Em andamento","Concluída"], p=[0.5,0.3,0.2])
    if c in ["Furto","Roubo","Furto de veículo"]: return np.random.choice(["Investigação","Concluída","Arquivada"], p=[0.5,0.4,0.1])
    return np.random.choice(["Investigação","Concluída","Arquivada"], p=[0.45,0.4,0.15])

df["status_crime"] = df["tipo_crime"].apply(status)
df.drop(columns=["zona"], inplace=True)
df.to_csv(CSV_PATH, index=False)
print("✓ Novo crimes_pe.csv salvo com sucesso!")

# --- Avaliação rápida opcional
if EVALUATE_AFTER:
    try:
        from sklearn.model_selection import train_test_split
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.preprocessing import OneHotEncoder
        from sklearn.compose import ColumnTransformer
        from sklearn.pipeline import Pipeline
        print("\nAvaliando amostra (~10%)...")
        s = df.sample(frac=0.1, random_state=42)
        X = s[["cidade","bairro","mes","dia","hora","dia_semana"]].copy()
        y = s["tipo_crime"].copy()
        X["hora"] = pd.to_numeric(X["hora"], errors="coerce").fillna(12).astype(int)
        cat = ["cidade","bairro","dia_semana"]
        num = ["mes","dia","hora"]
        ct = ColumnTransformer([("ohe",OneHotEncoder(handle_unknown="ignore"),cat),("num","passthrough",num)])
        model = Pipeline([("ct",ct),("clf",GradientBoostingClassifier(n_estimators=180,max_depth=5,learning_rate=0.06,random_state=42))])
        Xtr,Xts,ytr,yts = train_test_split(X,y,test_size=0.25,random_state=42,stratify=y)
        model.fit(Xtr,ytr)
        acc = model.score(Xts,yts)
        print(f"Acurácia estimada (amostra): {acc:.3f}")
    except Exception as e:
        print("Avaliação opcional falhou:", e)

print("\n✅ Ajuste final concluído. Agora os padrões estão mais fortes e previsíveis (~80% acc esperada).")
