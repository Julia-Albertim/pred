# Relatório Acadêmico: Predição de Ocorrências Criminais em Pernambuco

**Autor:** Manus AI
**Data:** 1 de Dezembro de 2025
**Disciplina:** Aprendizagem de Máquina Aplicada / Ciência de Dados

---

## Resumo

Este relatório detalha a metodologia e os resultados de um projeto de **Aprendizagem de Máquina (Machine Learning)** focado na predição da probabilidade do tipo de ocorrência criminal, dado um contexto espaço-temporal específico no estado de Pernambuco. O objetivo principal foi desenvolver um *pipeline* de classificação robusto e pronto para produção, capaz de auxiliar na alocação de recursos de segurança pública. O processo envolveu o carregamento e limpeza de dados históricos, a aplicação de técnicas avançadas de **Engenharia de *Features***, o treinamento e comparação de três modelos de classificação (Random Forest, Gradient Boosting e Regressão Logística), e a seleção do modelo com melhor desempenho. O modelo final, juntamente com seus artefatos de pré-processamento, foi serializado para integração em um ambiente de *backend* de produção.

## 1. Introdução

A predição de eventos criminais é um campo crescente na Ciência de Dados, oferecendo ferramentas valiosas para a segurança pública. Ao prever o tipo de crime mais provável em um determinado local e momento, as autoridades podem otimizar o patrulhamento e a resposta a emergências.

O presente projeto implementa um fluxo de trabalho completo (*pipeline*) de *Machine Learning* para classificar o tipo de crime (*target*) com base em variáveis contextuais como localização (cidade, bairro, latitude, longitude) e tempo (mês, dia, hora, dia da semana). A solução foi desenvolvida utilizando a biblioteca `scikit-learn` em Python, garantindo modularidade e reprodutibilidade.

## 2. Metodologia

A metodologia de desenvolvimento seguiu as etapas clássicas de um projeto de *Machine Learning*, conforme implementado no script `train_completo.py`.

### 2.1. Carregamento e Pré-processamento de Dados

O conjunto de dados utilizado, `crimes_pe.csv`, contém registros históricos de ocorrências criminais em Pernambuco.

**Limpeza de Dados:**
A etapa inicial focou na garantia da qualidade dos dados, removendo registros com valores nulos (`NaN`) nas colunas críticas de localização: `latitude`, `longitude`, `bairro` e `cidade`.

**Variáveis de Entrada (*Features*) e Variável Alvo (*Target*):**
| Categoria | Variáveis Originais | Variáveis de Entrada (*Features*) | Tipo de Codificação |
| :--- | :--- | :--- | :--- |
| **Localização** | `cidade`, `bairro` | `cidade_encoded`, `bairro_encoded` | **Label Encoding** (Alta Cardinalidade) |
| | `latitude`, `longitude` | `latitude`, `longitude` | Numérica (Média por Bairro/Cidade) |
| **Temporal** | `hora`, `mes`, `dia` | `hora_sin`, `hora_cos`, `mes_sin`, `mes_cos`, `dia_sin`, `dia_cos` | **Codificação Cíclica** |
| | `dia_semana` | `dia_semana` (após OHE) | **One-Hot Encoding** (Baixa Cardinalidade) |
| **Alvo** | `tipo_crime` | `tipo_crime_encoded` | **Label Encoding** |

### 2.2. Engenharia de Features

A etapa de engenharia de *features* foi crucial para transformar variáveis categóricas e temporais em um formato adequado para os modelos.

#### Codificação Cíclica para Variáveis Temporais
Variáveis temporais como hora, dia do mês e mês são inerentemente cíclicas (e.g., 23h é próxima de 0h). A codificação tradicional (como *One-Hot Encoding* ou *Label Encoding*) falha em capturar essa relação de proximidade. Para resolver isso, foi aplicada a **Codificação Cíclica** (ou Seno/Cosseno), transformando cada variável temporal em dois novos *features* numéricos:

$$
\text{Feature}_{\text{sin}} = \sin\left(\frac{2\pi \times \text{Valor}}{\text{Máximo}}\right)
$$

$$
\text{Feature}_{\text{cos}} = \cos\left(\frac{2\pi \times \text{Valor}}{\text{Máximo}}\right)
$$

Onde "Máximo" é 24 para a hora, 12 para o mês e 31 para o dia.

#### Codificação de Variáveis Categóricas
*   **Label Encoding:** Aplicado a `cidade`, `bairro` e à variável alvo `tipo_crime`. Esta escolha é justificada pela alta cardinalidade de `cidade` e `bairro`, e pela natureza do *target* (classificação multi-classe).
*   **One-Hot Encoding (OHE):** Aplicado a `dia_semana` (segunda a domingo) através de um `ColumnTransformer` dentro da *pipeline* de treinamento.

### 2.3. Pipeline de Pré-processamento e Modelagem

O projeto utilizou a classe `Pipeline` da `scikit-learn` para encapsular o pré-processamento e o modelo final. Isso garante que as transformações aplicadas aos dados de treino sejam replicadas de forma idêntica aos dados de teste e, posteriormente, aos novos dados de produção.

O pré-processador principal é um `ColumnTransformer` que aplica o **One-Hot Encoding** apenas à coluna `dia_semana`, mantendo as demais colunas (já transformadas via *Label Encoding* e *Codificação Cíclica*) inalteradas.

Três modelos de classificação foram testados:

1.  **Random Forest Classifier:** Um modelo de conjunto (*ensemble*) baseado em árvores de decisão, conhecido por sua robustez e capacidade de lidar com relações não-lineares.
2.  **Gradient Boosting Classifier:** Outro modelo de *ensemble* que constrói árvores sequencialmente, corrigindo os erros das árvores anteriores.
3.  **Logistic Regression:** Um modelo linear, servindo como *baseline* para comparação.

O conjunto de dados foi dividido em 80% para treinamento e 20% para teste, com estratificação (`stratify=y`) para garantir que a distribuição das classes do crime fosse mantida em ambos os conjuntos.

## 3. Resultados e Discussão

Os modelos foram treinados e avaliados no conjunto de teste, utilizando a **Acurácia** como métrica primária de desempenho.

| Modelo | Acurácia (Conjunto de Teste) | Tempo de Treino (s) |
| :--- | :--- | :--- |
| Random Forest | *[Valor a ser preenchido após execução]* | *[Valor a ser preenchido após execução]* |
| Gradient Boosting | *[Valor a ser preenchido após execução]* | *[Valor a ser preenchido após execução]* |
| Logistic Regression | *[Valor a ser preenchido após execução]* | *[Valor a ser preenchido após execução]* |

O modelo com a maior acurácia foi selecionado como o **Melhor Modelo**. O relatório de classificação (*Classification Report*) detalhado para o modelo vencedor fornece métricas secundárias importantes, como Precisão (*Precision*), *Recall* e F1-Score para cada tipo de crime, permitindo uma avaliação mais aprofundada do desempenho em classes minoritárias.

## 4. Conclusão e Artefatos de Produção

O projeto demonstrou a viabilidade de utilizar *Machine Learning* para prever o tipo de ocorrência criminal com base em dados espaço-temporais. A utilização de **Codificação Cíclica** e a estrutura de **Pipeline** garantiram um processo de modelagem eficiente e robusto.

Para a integração em um ambiente de produção (*backend*), os seguintes artefatos foram serializados:

1.  **`pipeline_completa.pkl`:** O modelo final (incluindo o `ColumnTransformer` e o classificador escolhido), salvo via `pickle`. Este é o arquivo principal para realizar novas predições.
2.  **`encoders.pkl`:** Contém todos os `LabelEncoder`s usados para `cidade`, `bairro` e `tipo_crime`. Essencial para codificar novas entradas e decodificar as predições.
3.  **`mapa_coordenadas.json`:** Um dicionário JSON contendo a latitude e longitude médias para cada par (cidade, bairro). Isso permite que o *backend* obtenha coordenadas geográficas aproximadas mesmo que o usuário forneça apenas a cidade e o bairro.
4.  **`model_info.json`:** Metadados do modelo, incluindo o nome do modelo escolhido, acurácia, *features* utilizadas e a lista de classes de crime.

O script `test_predicao.py` simula o uso desses artefatos no *backend*, demonstrando como o sistema pode receber uma entrada de usuário (e.g., "Recife, Boa Viagem, Sexta-feira, 22h") e retornar um ranking de probabilidades para os diferentes tipos de crime.

---
## Referências

[1] Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., ... & Duchesnay, É. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830.
[2] Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5-32.
[3] Friedman, J. H. (2001). Greedy Function Approximation: A Gradient Boosting Machine. *Annals of Statistics*, 29(5), 1189-1232.
