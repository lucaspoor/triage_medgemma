import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score

plt.rcParams.update({'font.size': 10.5, 'axes.spines.top': False, 'axes.spines.right': False})

df_base = pd.read_csv("resultados_gemma3_4b.csv")
df_med = pd.read_csv("resultados_medgemma_4b.csv")
df_nube = pd.read_csv("resultados_chatgpt_nube.csv")
df = pd.concat([df_base, df_med, df_nube], ignore_index=True)

base_rn = df_med[df_med['modo'] == '0_shot'].dropna(subset=['KTAS_RN'])
acc_rn = accuracy_score(base_rn['KTAS_expert'], base_rn['KTAS_RN'].astype(int)) * 100
acc1_rn = (abs(base_rn['KTAS_expert'] - base_rn['KTAS_RN'].astype(int)) <= 1).mean() * 100

modelos_info = [
    ('gemma3_4b', 'Gemma-3-4B (Base)', '#8d99ae'),
    ('medgemma_4b', 'MedGemma-4B (Médico)', '#2b5c8f'),
    ('chatgpt_nube', 'ChatGPT (Nube)', '#e07a5f')
]
modos = ['0_shot', 'intra_dominio_3shot', 'cruzado_3shot']
etiquetas_modo = ['0-Shot\n(Sin ejemplos)', 'Intra-Dominio\n(3-Shot)', 'Cruzado\n(3-Shot)']

# --- GRÁFICO 1: Exactitud Global y Tolerancia ±1 vs Enfermero RN ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
x = np.arange(len(modos))
w = 0.26

for idx, (metrica, titulo, ref_hum) in enumerate([
    ('exact', 'Exactitud Exacta KTAS (%)', acc_rn),
    ('tol1', 'Exactitud Tolerancia ±1 Nivel (%)', acc1_rn)
]):
    ax = axes[idx]
    for j, (mod_id, mod_lbl, col) in enumerate(modelos_info):
        vals = []
        for m in modos:
            sub = df[(df['modelo'] == mod_id) & (df['modo'] == m)]
            if metrica == 'exact':
                vals.append(accuracy_score(sub['KTAS_expert'], sub['pred']) * 100)
            else:
                vals.append((abs(sub['KTAS_expert'] - sub['pred']) <= 1).mean() * 100)
        bars = ax.bar(x + (j - 1) * w, vals, w, label=mod_lbl, color=col)
        for b in bars:
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 1.1, f"{b.get_height():.1f}%",
                    ha='center', va='bottom', fontsize=8, fontweight='bold')

    ax.axhline(ref_hum, color='#2a9d8f', linestyle='--', linewidth=2, label=f'Enfermero RN ({ref_hum:.1f}%)')
    ax.set_title(titulo, fontweight='bold', pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(etiquetas_modo)
    ax.set_ylim(0, 114)
    ax.grid(axis='y', alpha=0.25)
    if idx == 1:
        ax.legend(loc='lower right', framealpha=0.95)

plt.tight_layout()
plt.savefig("fig1_comparacion_global.png", dpi=300)
plt.close()

# --- GRÁFICO 2: Seguridad Clínica (Sub-triaje vs Acierto vs Sobre-triaje) ---
fig, ax = plt.subplots(figsize=(11.5, 7))
categorias, sub_v, ok_v, sob_v = [], [], [], []

for mod_id, mod_lbl, _ in modelos_info:
    for m, m_lbl in [('0_shot', '0-Shot'), ('intra_dominio_3shot', 'Intra-3S'), ('cruzado_3shot', 'Cruzado-3S')]:
        sub = df[(df['modelo'] == mod_id) & (df['modo'] == m)]
        categorias.append(f"{mod_lbl} ({m_lbl})")
        sub_v.append((sub['pred'] > sub['KTAS_expert']).mean() * 100)
        ok_v.append((sub['pred'] == sub['KTAS_expert']).mean() * 100)
        sob_v.append((sub['pred'] < sub['KTAS_expert']).mean() * 100)

y = np.arange(len(categorias))
ax.barh(y, sub_v, color='#d62828', label='Sub-triaje (Riesgo: pred > real)')
ax.barh(y, ok_v, left=sub_v, color='#2a9d8f', label='Acierto Exacto')
ax.barh(y, sob_v, left=np.array(sub_v)+np.array(ok_v), color='#f4a261', label='Sobre-triaje (pred < real)')

for i in range(len(y)):
    ax.text(sub_v[i]/2, y[i], f"{sub_v[i]:.1f}%", va='center', ha='center', color='white', fontweight='bold', fontsize=8.5)
    ax.text(sub_v[i] + ok_v[i]/2, y[i], f"{ok_v[i]:.1f}%", va='center', ha='center', color='white', fontweight='bold', fontsize=8.5)
    ax.text(sub_v[i] + ok_v[i] + sob_v[i]/2, y[i], f"{sob_v[i]:.1f}%", va='center', ha='center', color='black', fontweight='bold', fontsize=8.5)

ax.set_yticks(y)
ax.set_yticklabels(categorias)
ax.invert_yaxis()
ax.set_xlabel('Porcentaje de pacientes (%)')
ax.set_title('Distribución de Errores Clínicos en Triaje KTAS (n=90)', fontweight='bold', pad=12)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.10), ncol=3)
plt.tight_layout()
plt.savefig("fig2_seguridad_clinica.png", dpi=300)
plt.close()

# --- GRÁFICO 3: Rendimiento por Dominio Clínico ---
dominios = ['Cardiopulmonar', 'Abdominal_GI', 'Trauma_MSK']
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), sharey=True)

for idx, (mod_id, titulo, _) in enumerate(modelos_info):
    ax = axes[idx]
    xd = np.arange(len(dominios))
    wd = 0.25
    for j, (m, lbl, col) in enumerate([
        ('0_shot', '0-Shot', '#8d99ae'),
        ('intra_dominio_3shot', 'Intra-3S', '#2b5c8f'),
        ('cruzado_3shot', 'Cruzado-3S', '#e07a5f')
    ]):
        vals = [
            accuracy_score(
                df[(df['modelo'] == mod_id) & (df['modo'] == m) & (df['dominio'] == d)]['KTAS_expert'],
                df[(df['modelo'] == mod_id) & (df['modo'] == m) & (df['dominio'] == d)]['pred']
            ) * 100 for d in dominios
        ]
        bars = ax.bar(xd + (j - 1)*wd, vals, wd, label=lbl, color=col)
        for b in bars:
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 1, f"{b.get_height():.0f}%",
                    ha='center', va='bottom', fontsize=8, fontweight='bold')

    ax.set_title(titulo, fontweight='bold')
    ax.set_xticks(xd)
    ax.set_xticklabels(dominios)
    ax.set_ylim(0, 95)
    ax.grid(axis='y', alpha=0.25)
    if idx == 2:
        ax.legend(loc='upper right')

axes[0].set_ylabel('Exactitud Exacta (%)')
plt.suptitle('Efecto del Few-Shot por Especialidad Clínica', fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig("fig3_dominios_clinicos.png", dpi=300, bbox_inches='tight')
plt.close()

# --- GRÁFICO 4: Impacto del Vocabulario Médico (Jerga Compleja vs Texto Simple) ---
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
tipos_nlp = ['Jerga_Compleja', 'Texto_Simple']

for idx, (mod_id, titulo, _) in enumerate(modelos_info):
    ax = axes[idx]
    xn = np.arange(len(tipos_nlp))
    wn = 0.25
    for j, (m, lbl, col) in enumerate([
        ('0_shot', '0-Shot', '#8d99ae'),
        ('intra_dominio_3shot', 'Intra-3S', '#2b5c8f'),
        ('cruzado_3shot', 'Cruzado-3S', '#e07a5f')
    ]):
        vals = [
            accuracy_score(
                df[(df['modelo'] == mod_id) & (df['modo'] == m) & (df['complejidad_nlp'] == t)]['KTAS_expert'],
                df[(df['modelo'] == mod_id) & (df['modo'] == m) & (df['complejidad_nlp'] == t)]['pred']
            ) * 100 for t in tipos_nlp
        ]
        bars = ax.bar(xn + (j - 1)*wn, vals, wn, label=lbl, color=col)
        for b in bars:
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 1, f"{b.get_height():.1f}%",
                    ha='center', va='bottom', fontsize=8, fontweight='bold')

    ax.set_title(titulo, fontweight='bold')
    ax.set_xticks(xn)
    ax.set_xticklabels(['Jerga Compleja', 'Texto Simple'])
    ax.set_ylim(0, 95)
    ax.grid(axis='y', alpha=0.25)
    if idx == 2:
        ax.legend(loc='upper left')

axes[0].set_ylabel('Exactitud Exacta (%)')
plt.suptitle('Impacto del Vocabulario Médico ante Jerga Clínica vs. Texto Simple', fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig("fig4_complejidad_nlp.png", dpi=300, bbox_inches='tight')
plt.close()

print("4 gráficos actualizados con los 3 modelos + Enfermero RN.")
