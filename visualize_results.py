import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Configurar estilo
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 10)

# Dados dos modelos
modelos_data = {
    'Modelo': ['Random Forest', 'Gradient Boosting', 'Logistic Regression'],
    'Acurácia (%)': [18.98, 24.89, 13.24],
    'Tempo de Treino (s)': [1.53, 21.39, 11.58]
}

df_modelos = pd.DataFrame(modelos_data)

# Criar figura com subplots
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('COMPARAÇÃO DE MODELOS - PREDIÇÃO DE CRIMES PE', fontsize=18, fontweight='bold', y=0.995)

# 1. Gráfico de barras - Acurácia
ax1 = axes[0, 0]
colors = ['#3498db', '#2ecc71', '#e74c3c']
bars1 = ax1.bar(df_modelos['Modelo'], df_modelos['Acurácia (%)'], color=colors, alpha=0.8, edgecolor='black')
ax1.set_ylabel('Acurácia (%)', fontsize=12, fontweight='bold')
ax1.set_title('Acurácia por Modelo', fontsize=14, fontweight='bold')
ax1.set_ylim(0, 30)
ax1.grid(axis='y', alpha=0.3)

# Adicionar valores nas barras
for bar in bars1:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.2f}%',
             ha='center', va='bottom', fontsize=11, fontweight='bold')

# Destacar o melhor
ax1.text(1, 26, '🏆 MELHOR', ha='center', fontsize=12, fontweight='bold', color='#2ecc71')

# 2. Gráfico de barras - Tempo de treino
ax2 = axes[0, 1]
bars2 = ax2.bar(df_modelos['Modelo'], df_modelos['Tempo de Treino (s)'], color=colors, alpha=0.8, edgecolor='black')
ax2.set_ylabel('Tempo (segundos)', fontsize=12, fontweight='bold')
ax2.set_title('Tempo de Treinamento por Modelo', fontsize=14, fontweight='bold')
ax2.grid(axis='y', alpha=0.3)

# Adicionar valores nas barras
for bar in bars2:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.2f}s',
             ha='center', va='bottom', fontsize=11, fontweight='bold')

# 3. Gráfico de dispersão - Acurácia vs Tempo
ax3 = axes[1, 0]
scatter = ax3.scatter(df_modelos['Tempo de Treino (s)'], df_modelos['Acurácia (%)'], 
                      s=300, c=colors, alpha=0.8, edgecolor='black', linewidth=2)
ax3.set_xlabel('Tempo de Treino (s)', fontsize=12, fontweight='bold')
ax3.set_ylabel('Acurácia (%)', fontsize=12, fontweight='bold')
ax3.set_title('Trade-off: Acurácia vs Tempo de Treino', fontsize=14, fontweight='bold')
ax3.grid(alpha=0.3)

# Adicionar labels nos pontos
for i, modelo in enumerate(df_modelos['Modelo']):
    ax3.annotate(modelo, 
                 (df_modelos['Tempo de Treino (s)'][i], df_modelos['Acurácia (%)'][i]),
                 xytext=(10, 10), textcoords='offset points',
                 fontsize=10, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.5', facecolor=colors[i], alpha=0.3))

# 4. Tabela comparativa
ax4 = axes[1, 1]
ax4.axis('tight')
ax4.axis('off')

# Criar tabela
table_data = []
for i, row in df_modelos.iterrows():
    table_data.append([
        row['Modelo'],
        f"{row['Acurácia (%)']:.2f}%",
        f"{row['Tempo de Treino (s)']:.2f}s"
    ])

table = ax4.table(cellText=table_data,
                  colLabels=['Modelo', 'Acurácia', 'Tempo'],
                  cellLoc='center',
                  loc='center',
                  colWidths=[0.4, 0.3, 0.3])

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 2.5)

# Estilizar cabeçalho
for i in range(3):
    table[(0, i)].set_facecolor('#34495e')
    table[(0, i)].set_text_props(weight='bold', color='white')

# Estilizar linhas
for i in range(1, 4):
    for j in range(3):
        table[(i, j)].set_facecolor(colors[i-1])
        table[(i, j)].set_alpha(0.3)
        if i == 2:  # Destacar melhor modelo
            table[(i, j)].set_edgecolor('#2ecc71')
            table[(i, j)].set_linewidth(3)

ax4.set_title('Resumo Comparativo', fontsize=14, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig('comparacao_modelos.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico de comparação salvo em: comparacao_modelos.png")

# Criar gráfico de exemplo de probabilidades
fig2, ax = plt.subplots(figsize=(12, 8))

# Dados do exemplo
crimes = ['Tráfico', 'Roubo', 'Lesão corporal', 'Estupro', 'Invasão de\npropriedade', 
          'Homicídio', 'Latrocínio', 'Furto', 'Furto de\nveículo']
probabilidades = [25.12, 22.27, 20.35, 7.61, 6.93, 5.60, 5.22, 3.56, 3.34]

# Criar cores gradientes
colors_grad = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(crimes)))

bars = ax.barh(crimes, probabilidades, color=colors_grad, alpha=0.8, edgecolor='black', linewidth=1.5)

ax.set_xlabel('Probabilidade (%)', fontsize=13, fontweight='bold')
ax.set_title('EXEMPLO DE PREDIÇÃO: Recife - Boa Viagem - Dia 15 - 22h', 
             fontsize=15, fontweight='bold', pad=20)
ax.set_xlim(0, 30)
ax.grid(axis='x', alpha=0.3)

# Adicionar valores nas barras
for i, (bar, prob) in enumerate(zip(bars, probabilidades)):
    width = bar.get_width()
    ax.text(width + 0.5, bar.get_y() + bar.get_height()/2.,
            f'{prob:.2f}%',
            ha='left', va='center', fontsize=11, fontweight='bold')

# Destacar top 3
for i in range(3):
    bars[i].set_linewidth(3)
    bars[i].set_edgecolor('#e74c3c')

plt.tight_layout()
plt.savefig('exemplo_predicao.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico de exemplo de predição salvo em: exemplo_predicao.png")

print("\n✓ Todas as visualizações foram geradas com sucesso!")
