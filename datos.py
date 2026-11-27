import pandas as pd
import re
import json

df = pd.read_csv("triage.csv")

# 1. Limpieza base: acuity válido, texto presente y máximo 2 signos vitales faltantes
df = df[df['acuity'].isin([1.0, 2.0, 3.0, 4.0, 5.0])].copy()
df = df.dropna(subset=['chiefcomplaint'])
df['acuity'] = df['acuity'].astype(int)

vitales = ['temperature', 'heartrate', 'resprate', 'o2sat', 'sbp', 'dbp']
df = df[df[vitales].isna().sum(axis=1) <= 2].copy()

# 2. Clasificación por dominio capturando jerga real, siglas y variaciones de lenguaje natural
patrones_dominio = {
    'Cardiopulmonar': r'\b(chest|cp|c/p|sob|doe|dyspnea|shortness of breath|angina|palpitations|tightness|syncope|presyncope|hypoxia|wheezing)\b',
    'Abdominal_GI': r'\b(abd|abdominal|epigastric|ruq|rlq|luq|llq|n/v|n/v/d|nausea|vomiting|diarrhea|melena|hematemesis|gi bleed|flank pain)\b',
    'Trauma_MSK': r'\b(fall|s/p|mvc|mva|fx|fracture|lac|laceration|ankle|wrist|knee|shoulder|back pain|inj|injury|swelling|burn|assault)\b'
}

def asignar_dominio(cc):
    texto = str(cc).lower()
    coincidencias = [dom for dom, pat in patrones_dominio.items() if re.search(pat, texto)]
    return coincidencias[0] if len(coincidencias) == 1 else None

df['dominio'] = df['chiefcomplaint'].apply(asignar_dominio)
df_dom = df.dropna(subset=['dominio']).copy()

def medir_complejidad_nlp(cc):
    texto = str(cc).strip()
    tiene_simbolos = bool(re.search(r'[/,+\-&;]', texto))
    es_compuesto = len(texto.split()) >= 3
    tiene_siglas = bool(re.search(r'\b(s/p|c/p|cp|sob|doe|n/v|loc|mvc|fx|ruq|rlq|r/o|hx|w/)\b', texto.lower()))
    return "Jerga_Compleja" if (tiene_simbolos or es_compuesto or tiene_siglas) else "Texto_Simple"

df_dom['complejidad_nlp'] = df_dom['chiefcomplaint'].apply(medir_complejidad_nlp)

# 3. Pool Few-Shot sin fuga de paciente (subject_id)
ejemplos_few_shot = {}
subjects_usados = set()

for dom in ['Cardiopulmonar', 'Abdominal_GI', 'Trauma_MSK']:
    sub = df_dom[df_dom['dominio'] == dom]
    seleccion = []
    for esi in [1, 2, 3, 4, 5]:
        candidatos = sub[(sub['acuity'] == esi) & (~sub['subject_id'].isin(subjects_usados))]
        # Solo extraer ejemplo si quedan al menos 2 pacientes más para el test set
        if len(candidatos) >= 3:
            ricos = candidatos[candidatos['complejidad_nlp'] == "Jerga_Compleja"]
            pool_cand = ricos if len(ricos) > 0 else candidatos
            fila = pool_cand.sample(n=1, random_state=42).iloc[0]
            subjects_usados.add(fila['subject_id'])
            seleccion.append(fila.to_dict())
    ejemplos_few_shot[dom] = seleccion

df_disp = df_dom[~df_dom['subject_id'].isin(subjects_usados)].copy()

# 4. Muestreo homogéneo adaptativo (tope 18 por ESI; se ajusta al máximo real disponible)
test_frames = []
OBJETIVO_POR_ESI = 18

for esi in [1, 2, 3, 4, 5]:
    sub_esi = df_disp[df_disp['acuity'] == esi]
    if len(sub_esi) == 0:
        continue

    meta_esi = min(OBJETIVO_POR_ESI, len(sub_esi))
    muestra_esi = []
    dominios_orden = ['Cardiopulmonar', 'Abdominal_GI', 'Trauma_MSK']
    restantes = meta_esi

    for i, dom in enumerate(dominios_orden):
        sub_dom = sub_esi[sub_esi['dominio'] == dom]
        objetivo = restantes // (len(dominios_orden) - i)
        tomar = min(len(sub_dom), objetivo)
        if tomar > 0:
            muestra_esi.append(sub_dom.sample(n=tomar, random_state=42))
            restantes -= tomar

    df_esi_parcial = pd.concat(muestra_esi) if muestra_esi else pd.DataFrame()
    if len(df_esi_parcial) < meta_esi:
        remanente = sub_esi[~sub_esi['stay_id'].isin(df_esi_parcial['stay_id'])]
        faltan = min(meta_esi - len(df_esi_parcial), len(remanente))
        if faltan > 0:
            df_esi_parcial = pd.concat([df_esi_parcial, remanente.sample(n=faltan, random_state=42)])

    test_frames.append(df_esi_parcial)

df_test = pd.concat(test_frames).sample(frac=1, random_state=42).reset_index(drop=True)

# 5. Guardar archivos limpios (sin acuity en entrada)
cols_entrada = [
    'subject_id', 'stay_id', 'dominio', 'complejidad_nlp',
    'temperature', 'heartrate', 'resprate', 'o2sat', 'sbp', 'dbp', 'pain', 'chiefcomplaint'
]
df_test[cols_entrada].to_csv("test_90_dominios.csv", index=False)
df_test[['stay_id', 'dominio', 'complejidad_nlp', 'acuity']].to_csv("ground_truth_90.csv", index=False)

with open("pool_ejemplos_dominios.json", "w") as f:
    json.dump(
        ejemplos_few_shot,
        f,
        indent=2,
        default=lambda x: None if pd.isna(x) else x.item() if hasattr(x, 'item') else x
    )

print(f"=== DATASET GENERADO ({len(df_test)} CASOS TOTALES) ===")
print("\n1. Distribución por ESI:")
print(df_test['acuity'].value_counts().sort_index())
print("\n2. Distribución por Dominio:")
print(df_test['dominio'].value_counts())
print("\n3. Complejidad de Lenguaje Natural:")
print(df_test['complejidad_nlp'].value_counts())
print("\n4. Ejemplos Few-Shot guardados por dominio:", {k: len(v) for k, v in ejemplos_few_shot.items()})
