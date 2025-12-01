# Sistema de Predição de Probabilidade de Crimes - Pernambuco

## 📊 Visão Geral

Sistema de Machine Learning para predição de **probabilidades de ocorrência de crimes** em Pernambuco, baseado em **cidade, bairro, dia e hora**.

## 🎯 Objetivo

Prever a **chance/probabilidade de cada tipo de crime** ocorrer em determinadas condições, permitindo análise de risco e tomada de decisões informadas.

## 📁 Estrutura do Projeto

```
crime_prediction/
├── models/
│   ├── modelo.pkl           # Modelo treinado (Gradient Boosting)
│   ├── encoders.pkl         # Encoders para variáveis categóricas
│   └── model_info.json      # Metadados do modelo
├── crimes_pe.csv            # Dataset original (60.000 registros)
├── train_model.py           # Script de treinamento
├── test_model.py            # Script de teste
├── visualize_results.py     # Script de visualização
├── comparacao_modelos.png   # Gráfico comparativo dos modelos
└── exemplo_predicao.png     # Exemplo de predição visual
```

## 🔧 Variáveis Utilizadas

### Features (Entrada)
- **CIDADE**: Recife, Olinda, Jaboatão dos Guararapes
- **BAIRRO**: 52 bairros diferentes
- **DIA**: 1-31
- **HORA**: 0-23

### Target (Saída)
- **TIPO_CRIME**: Probabilidades para 9 tipos de crimes
  - Tráfico
  - Roubo
  - Furto
  - Homicídio
  - Lesão corporal
  - Latrocínio
  - Furto de veículo
  - Invasão de propriedade
  - Estupro

## 📈 Resultados do Treinamento

### Comparação de Modelos

| Modelo                | Acurácia | Tempo de Treino |
|-----------------------|----------|-----------------|
| **Gradient Boosting** | **24.89%** | **21.39s** |
| Random Forest         | 18.98%   | 1.53s           |
| Logistic Regression   | 13.24%   | 11.58s          |

**🏆 Melhor Modelo: Gradient Boosting**

### Métricas Detalhadas (Gradient Boosting)

```
                        precision    recall  f1-score   support
               Estupro       0.17      0.07      0.10      1210
                 Furto       0.25      0.46      0.33      1377
      Furto de veículo       0.23      0.34      0.27      1306
             Homicídio       0.24      0.16      0.19      1373
Invasão de propriedade       0.18      0.08      0.11      1230
            Latrocínio       0.18      0.07      0.10      1306
        Lesão corporal       0.27      0.24      0.25      1323
                 Roubo       0.29      0.37      0.32      1429
               Tráfico       0.28      0.39      0.32      1446
              accuracy                           0.25     12000
```

## 💻 Como Usar o Modelo

### 1. Carregar Modelo e Encoders

```python
import pickle
import numpy as np

# Carregar modelo
with open('models/modelo.pkl', 'rb') as f:
    modelo = pickle.load(f)

# Carregar encoders
with open('models/encoders.pkl', 'rb') as f:
    encoders = pickle.load(f)
```

### 2. Fazer Predição

```python
def prever_probabilidades(cidade, bairro, dia, hora):
    # Encodar variáveis categóricas
    cidade_enc = encoders['cidade'].transform([cidade])[0]
    bairro_enc = encoders['bairro'].transform([bairro])[0]
    
    # Criar array de features
    X = np.array([[cidade_enc, bairro_enc, dia, hora]])
    
    # Obter probabilidades
    probabilidades = modelo.predict_proba(X)[0]
    
    # Criar ranking de crimes por probabilidade
    crimes_probs = list(zip(encoders['tipo_crime'].classes_, probabilidades))
    crimes_probs_sorted = sorted(crimes_probs, key=lambda x: x[1], reverse=True)
    
    return crimes_probs_sorted
```

### 3. Exemplo de Uso

```python
# Entrada
resultado = prever_probabilidades(
    cidade='Recife',
    bairro='Boa Viagem',
    dia=15,
    hora=22
)

# Saída (Top 5)
# [
#   ('Tráfico', 0.2512),           # 25.12%
#   ('Roubo', 0.2227),             # 22.27%
#   ('Lesão corporal', 0.2035),    # 20.35%
#   ('Estupro', 0.0761),           # 7.61%
#   ('Invasão de propriedade', 0.0693)  # 6.93%
# ]
```

## 🌐 Integração com Aplicação Web

### Backend (app.py)

```python
from flask import Flask, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

# Carregar modelo na inicialização
with open('models/modelo.pkl', 'rb') as f:
    modelo = pickle.load(f)

with open('models/encoders.pkl', 'rb') as f:
    encoders = pickle.load(f)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    
    # Extrair parâmetros
    cidade = data['cidade']
    bairro = data['bairro']
    dia = int(data['dia'])
    hora = int(data['hora'])
    
    # Encodar
    cidade_enc = encoders['cidade'].transform([cidade])[0]
    bairro_enc = encoders['bairro'].transform([bairro])[0]
    
    # Predição
    X = np.array([[cidade_enc, bairro_enc, dia, hora]])
    probabilidades = modelo.predict_proba(X)[0]
    
    # Formatar resultado
    resultado = []
    for crime, prob in zip(encoders['tipo_crime'].classes_, probabilidades):
        resultado.append({
            'crime': crime,
            'probabilidade': float(prob),
            'percentual': f"{prob*100:.2f}%"
        })
    
    # Ordenar por probabilidade
    resultado = sorted(resultado, key=lambda x: x['probabilidade'], reverse=True)
    
    return jsonify(resultado)

if __name__ == '__main__':
    app.run(debug=True)
```

### Frontend (Filtros)

O usuário deverá selecionar:
- **Cidade**: Dropdown com 3 opções (Recife, Olinda, Jaboatão dos Guararapes)
- **Bairro**: Dropdown com 52 opções (filtrado por cidade)
- **Dia**: Input numérico (1-31)
- **Hora**: Input numérico (0-23) ou slider

### Resposta da API

```json
[
  {
    "crime": "Tráfico",
    "probabilidade": 0.2512,
    "percentual": "25.12%"
  },
  {
    "crime": "Roubo",
    "probabilidade": 0.2227,
    "percentual": "22.27%"
  },
  ...
]
```

## 📊 Visualizações

- **comparacao_modelos.png**: Gráficos comparativos dos 3 modelos testados
- **exemplo_predicao.png**: Exemplo visual de predição de probabilidades

## 🚀 Próximos Passos

1. ✅ Modelo treinado e salvo
2. ✅ Encoders e metadados salvos
3. ⏳ Criar `app.py` (Backend Flask/FastAPI)
4. ⏳ Criar frontend com filtros interativos
5. ⏳ Deploy da aplicação

## 📝 Notas Importantes

- O modelo retorna **probabilidades**, não classificação única
- A acurácia de 24.89% é esperada para este tipo de problema (9 classes balanceadas)
- O modelo é mais útil para **análise de risco relativo** do que predição exata
- Quanto maior a probabilidade, maior o risco daquele tipo de crime

## 🔍 Informações Técnicas

- **Dataset**: 60.000 registros
- **Split**: 80% treino / 20% teste
- **Algoritmo**: Gradient Boosting Classifier
- **Features**: 4 (cidade_encoded, bairro_encoded, dia, hora)
- **Classes**: 9 tipos de crimes
- **Formato**: Classificação multiclasse com probabilidades

---

**Data do Treinamento**: 2025-11-17 21:56:17
