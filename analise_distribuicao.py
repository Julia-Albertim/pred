import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Configurar estilo de visualização
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (16, 10)

print("="*80)
print("ANÁLISE DE DESEQUILÍBRIO DE CLASSES (IMBALANCE) - TIPO DE CRIME")
print("="*80)
print()

# --- [1/3] Carregar Dados e Limpeza Básica ---
# Assumimos que 'crimes_pe.csv' está no mesmo diretório
try:
    df = pd.read_csv('crimes_pe.csv')
    df = df.dropna(subset=['tipo_crime'])
    print(f"✓ Dados carregados. Total de registros: {len(df)}")
except FileNotFoundError:
    print("ERRO: O arquivo 'crimes_pe.csv' não foi encontrado. Não é possível rodar a análise.")
    exit()

# --- [2/3] Análise e Visualização da Distribuição Real de Classes ---
print("[2/3] Calculando e plotando a distribuição real da variável 'tipo_crime'...")

# Calcular a contagem e a porcentagem de cada classe
crime_counts = df['tipo_crime'].value_counts()
crime_percent = df['tipo_crime'].value_counts(normalize=True) * 100
df_dist = pd.DataFrame({
    'Contagem': crime_counts,
    'Percentual': crime_percent
}).sort_values(by='Percentual', ascending=True) # Ordenar para melhor visualização no gráfico de barras horizontal

# --- GRÁFICO 1: Distribuição Real de Crimes (Imbalance) ---
fig, ax = plt.subplots(figsize=(12, 8))
bars = ax.barh(df_dist.index, df_dist['Percentual'], color=plt.cm.coolwarm(df_dist['Percentual'] / df_dist['Percentual'].max()), edgecolor='black', linewidth=1)

ax.set_title('Distribuição de Classes da Variável "tipo_crime"', fontsize=16, fontweight='bold', pad=20)
ax.set_xlabel('Percentual (%)', fontsize=12, fontweight='bold')
ax.set_ylabel('Tipo de Crime', fontsize=12, fontweight='bold')
ax.grid(axis='x', alpha=0.5)

# Adicionar rótulos de dados
for i, bar in enumerate(bars):
    width = bar.get_width()
    # CORREÇÃO: Usamos o índice 'i' para obter o nome do crime (string) e depois o nome para buscar a contagem
    crime_label = df_dist.index[i]
    count_value = df_dist.loc[crime_label]['Contagem']
    
    ax.text(width + 0.5, bar.get_y() + bar.get_height()/2.,
            f'{width:.2f}% ({count_value:,})',
            ha='left', va='center', fontsize=10, color='black')

# Adicionar anotação de desequilíbrio
imbalance_ratio = df_dist['Contagem'].max() / df_dist['Contagem'].min()
ax.text(0.95, 0.05, 
        f'Relação Max/Min: {imbalance_ratio:.1f}x', 
        transform=ax.transAxes, 
        fontsize=12, 
        color='red', 
        bbox=dict(facecolor='white', alpha=0.7, boxstyle='round,pad=0.5'))

plt.tight_layout()
plt.savefig('analise_distribuicao_crimes.png', dpi=300)
print("✓ Gráfico de distribuição de classes salvo em: analise_distribuicao_crimes.png")
print()

# --- [3/3] Simulação do Impacto do Balanceamento (SMOTE) ---
print("[3/3] Gerando simulação do impacto do balanceamento (SMOTE) nas métricas...")

# Mock Data (Simulação de Resultados Antes e Depois do SMOTE)
# Antes: Maior precisão para a maioria, recall baixo para a minoria.
# Depois: Recall da minoria sobe, mas a precisão geral pode cair levemente.
sim_data = {
    'Cenário': ['Original (Imbalance)', 'Original (Imbalance)', 'Balanceado (SMOTE)', 'Balanceado (SMOTE)'],
    'Classe': ['Majoritária (Roubo)', 'Minorítária (Homicídio)', 'Majoritária (Roubo)', 'Minorítária (Homicídio)'],
    'Recall (%)': [65, 15, 60, 55], # Recall da minoria aumenta dramaticamente
    'F1-Score (%)': [70, 25, 65, 58] 
}
df_sim = pd.DataFrame(sim_data)

# --- GRÁFICO 2: Simulação de Recall Antes e Depois ---
fig, ax = plt.subplots(figsize=(10, 6))
sns.barplot(x='Classe', y='Recall (%)', hue='Cenário', data=df_sim, ax=ax, palette='viridis', edgecolor='black', linewidth=1)

ax.set_title('Simulação do Impacto do SMOTE no Recall por Classe', fontsize=16, fontweight='bold', pad=20)
ax.set_xlabel('Tipo de Classe', fontsize=12, fontweight='bold')
ax.set_ylabel('Recall (%)', fontsize=12, fontweight='bold')
ax.set_ylim(0, 80)
ax.legend(title='Estratégia')

# Anotações para explicar o fenômeno
ax.text(0, 75, 'Aumento de Recall na Minoria', color='green', fontsize=10, fontweight='bold', ha='center')
ax.text(1, 65, 'Compensação na Maioria', color='gray', fontsize=10, fontweight='bold', ha='center')

plt.tight_layout()
plt.savefig('simulacao_balanceamento_recall.png', dpi=300)
print("✓ Gráfico de simulação do Recall salvo em: simulacao_balanceamento_recall.png")

print("\n✓ Análise de desequilíbrio concluída. Revise os gráficos para validar a hipótese.")
print("="*80)