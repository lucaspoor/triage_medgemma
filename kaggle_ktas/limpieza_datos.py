import pandas as pd
import glob
import re
import json

archivos = [f for f in glob.glob("*.csv") if not f.startswith(("ktas_", "resultados_"))]
ARCHIVO_CSV = archivos[0] if archivos else "data.csv"
print(f"Leyendo archivo: {ARCHIVO_CSV}")

with open(ARCHIVO_CSV, 'r', encoding='cp1252', errors='replace') as f:
    primera = f.readline()
separador = ';' if primera.count(';') > primera.count(',') else ','

df = pd.read_csv(
    ARCHIVO_CSV,
    sep=separador,
    encoding='cp1252',
    na_values=['', ' ', '#NULL!', 'NULL', 'nan']
)
df.columns = [c.strip() for c in df.columns]

# 1. Limpieza de etiquetas y texto válido
df['KTAS_expert'] = pd.to_numeric(df['KTAS_expert'], errors='coerce')
df['KTAS_RN'] = pd.to_numeric(df['KTAS_RN'], errors='coerce')
df = df[df['KTAS_expert'].isin([1, 2, 3, 4, 5])].copy()
df['KTAS_expert'] = df['KTAS_expert'].astype(int)

df = df.dropna(subset=['Chief_complain']).copy()
df['Chief_complain'] = df['Chief_complain'].astype(str).str.strip()
df = df[~df['Chief_complain'].isin(['', '?', '??', '???', 'nan'])].copy()

# 2. Convertir signos vitales a numérico y filtrar filas con >2 vitales faltantes
vitales = ['SBP', 'DBP', 'HR', 'RR', 'BT', 'Saturation']
for col in vitales + ['Age', 'NRS_pain']:
    df[col] = pd.to_numeric(df[col].astype(str).str.replace(',', '.'), errors='coerce')

df = df[df[vitales].isna().sum(axis=1) <= 2].copy()
df['row_id'] = df.index

# 3. Decodificar variables categóricas a lenguaje natural
mapa_sexo = {1: "Female", 2: "Male"}
mapa_llegada = {
    1: "Walking", 2: "Public Ambulance", 3: "Private Car",
    4: "Private Ambulance", 5: "Public Transport", 6: "Wheelchair", 7: "Other"
}
mapa_mental = {
    1: "Alert", 2: "Responds to Verbal", 3: "Responds to Pain", 4: "Unresponsive"
}
mapa_injury = {1: "Illness (Non-trauma)", 2: "Injury/Trauma"}

df['sex_txt'] = df['Sex'].map(mapa_sexo).fillna("Unknown")
df['arrival_txt'] = df['Arrival mode'].map(mapa_llegada).fillna("Unknown")
df['mental_txt'] = df['Mental'].map(mapa_mental).fillna("Alert")
df['injury_txt'] = df['Injury'].map(mapa_injury).fillna("Unknown")

# 4. Clasificar en 3 dominios clínicos conservando la variación NLP cruda
patrones_dominio = {
    'Cardiopulmonar': (
        r'\b(chest|cp|c/p|sob|doe|dyspnea|shortness of breath|angina|'
        r'palpitations|discomfort|syncope|presyncope|hypoxia|wheezing|cough)\b'
    ),
    'Abdominal_GI': (
        r'\b(abd|abdominal|epigastric|ruq|rlq|luq|llq|n/v|nausea|'
        r'vomiting|diarrhea|melena|hematemesis|ascites|distension|flank)\b'
    ),
    'Trauma_MSK': (
        r'\b(fall|s/p|mvc|mva|fx|fracture|lac|laceration|wound|burn|'
        r'ankle|wrist|arm|leg|hand|finger|knee|shoulder|back pain|lbp|'
        r'inj|injury|contusion)\b'
    )
}

def asignar_dominio(cc):
    texto = cc.lower()
    coincidencias = [dom for dom, pat in patrones_dominio.items() if re.search(pat, texto)]
    return coincidencias[0] if len(coincidencias) == 1 else None

df['dominio'] = df['Chief_complain'].apply(asignar_dominio)
df_dom = df.dropna(subset=['dominio']).copy()

def medir_complejidad_nlp(cc):
    tiene_simbolos = bool(re.search(r'[/,+\-&;()]', cc))
    es_compuesto = len(cc.split()) >= 3
    tiene_siglas = bool(re.search(r'\b(lt|rt|abd|lbp|ruq|rlq|luq|llq|sob|cp|s/p|fx|lac|nos)\b', cc.lower()))
    return "Jerga_Compleja" if (tiene_simbolos or es_compuesto or tiene_siglas) else "Texto_Simple"

df_dom['complejidad_nlp'] = df_dom['Chief_complain'].apply(medir_complejidad_nlp)

# 5. Separar Pool Few-Shot (3 ejemplos por dominio: KTAS 2, 3 y 4) sin fuga
ejemplos_few_shot = {}
ids_usados = set()

for dom in ['Cardiopulmonar', 'Abdominal_GI', 'Trauma_MSK']:
    sub = df_dom[df_dom['dominio'] == dom]
    seleccion = []
    for ktas in [2, 3, 4]:
        candidatos = sub[(sub['KTAS_expert'] == ktas) & (~sub['row_id'].isin(ids_usados))]
        if len(candidatos) >= 3:
            ricos = candidatos[candidatos['complejidad_nlp'] == "Jerga_Compleja"]
            pool_cand = ricos if len(ricos) > 0 else candidatos
            fila = pool_cand.sample(n=1, random_state=42).iloc[0]
            ids_usados.add(fila['row_id'])
            seleccion.append(fila.to_dict())
    ejemplos_few_shot[dom] = seleccion

df_disp = df_dom[~df_dom['row_id'].isin(ids_usados)].copy()

# 6. Construir Test Set homogéneo de 90 casos (30 por dominio)
test_frames = []
for dom in ['Cardiopulmonar', 'Abdominal_GI', 'Trauma_MSK']:
    sub_dom = df_disp[df_disp['dominio'] == dom]
    muestra_dom = []
    niveles = sorted(sub_dom['KTAS_expert'].unique())
    restantes = min(30, len(sub_dom))
    for i, k in enumerate(niveles):
        sub_k = sub_dom[sub_dom['KTAS_expert'] == k]
        objetivo = restantes // (len(niveles) - i)
        tomar = min(len(sub_k), objetivo)
        if tomar > 0:
            muestra_dom.append(sub_k.sample(n=tomar, random_state=42))
            restantes -= tomar
    df_p = pd.concat(muestra_dom)
    if len(df_p) < min(30, len(sub_dom)):
        rem = sub_dom[~sub_dom['row_id'].isin(df_p['row_id'])]
        faltan = min(30 - len(df_p), len(rem))
        df_p = pd.concat([df_p, rem.sample(n=faltan, random_state=42)])
    test_frames.append(df_p)

df_test = pd.concat(test_frames).sample(frac=1, random_state=42).reset_index(drop=True)

# 7. Guardar datasets limpios
cols_entrada = [
    'row_id', 'dominio', 'complejidad_nlp', 'sex_txt', 'Age', 'arrival_txt',
    'injury_txt', 'mental_txt', 'Chief_complain', 'NRS_pain',
    'SBP', 'DBP', 'HR', 'RR', 'BT', 'Saturation'
]
df_test[cols_entrada].to_csv("ktas_test_90.csv", index=False)
df_test[['row_id', 'dominio', 'complejidad_nlp', 'KTAS_expert', 'KTAS_RN']].to_csv("ktas_ground_truth_90.csv", index=False)

with open("ktas_pool_ejemplos.json", "w", encoding="utf-8") as f:
    json.dump(
        ejemplos_few_shot, f, indent=2, ensure_ascii=False,
        default=lambda x: None if pd.isna(x) else x.item() if hasattr(x, 'item') else x
    )

print(f"\n=== DATASET KTAS GENERADO ({len(df_test)} CASOS) ===")
print("\n1. Distribución por KTAS_expert:")
print(df_test['KTAS_expert'].value_counts().sort_index())
print("\n2. Distribución por Dominio:")
print(df_test['dominio'].value_counts())
print("\n3. Complejidad de Lenguaje Natural:")
print(df_test['complejidad_nlp'].value_counts())
print("\n4. Ejemplos Few-Shot por dominio:", {k: len(v) for k, v in ejemplos_few_shot.items()})
