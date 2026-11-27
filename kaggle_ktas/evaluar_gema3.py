import re
import json
import time
import requests
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import accuracy_score, cohen_kappa_score

MODELO_OLLAMA = "gemma3:4b"
NOMBRE_CORTO = "gemma3_4b"
URL_OLLAMA = "http://localhost:11434/api/generate"

df_test = pd.read_csv("ktas_test_90.csv")
df_gt = pd.read_csv("ktas_ground_truth_90.csv")
with open("ktas_pool_ejemplos.json", encoding="utf-8") as f:
    pool_ejemplos = json.load(f)

DOMINIO_CRUZADO = {
    'Cardiopulmonar': 'Trauma_MSK',
    'Abdominal_GI': 'Cardiopulmonar',
    'Trauma_MSK': 'Abdominal_GI'
}

def formatear_paciente(row, incluir_respuesta=False):
    age = f"{int(row['Age'])}y" if pd.notna(row['Age']) else "Unknown"
    bt = f"{row['BT']}" if pd.notna(row['BT']) else "Unknown"
    hr = f"{int(row['HR'])}" if pd.notna(row['HR']) else "Unknown"
    rr = f"{int(row['RR'])}" if pd.notna(row['RR']) else "Unknown"
    o2 = f"{int(row['Saturation'])}" if pd.notna(row['Saturation']) else "Unknown"
    sbp_ok = pd.notna(row['SBP']) and pd.notna(row['DBP'])
    bp = f"{int(row['SBP'])}/{int(row['DBP'])}" if sbp_ok else "Unknown"
    pain = f"{int(row['NRS_pain'])}/10" if pd.notna(row['NRS_pain']) else "Unknown"

    texto = (
        f"Patient: {age} {row['sex_txt']} | Arrival: {row['arrival_txt']} | "
        f"Type: {row['injury_txt']}\n"
        f"Chief Complaint: {str(row['Chief_complain']).strip()}\n"
        f"Mental: {row['mental_txt']} | Pain: {pain}\n"
        f"Vitals: Temp {bt}C | HR {hr} | RR {rr} | SpO2 {o2}% | BP {bp}"
    )
    if incluir_respuesta:
        texto += f"\nKTAS: {int(row['KTAS_expert'])}"
    return texto

def construir_prompt(row, modo):
    base = (
        "You are performing retrospective ED triage using the 5-level KTAS scale:\n"
        "1 = Resuscitation (immediate life/limb threat, unresponsive)\n"
        "2 = Emergent (high risk, severe distress/vital instability, altered mental)\n"
        "3 = Urgent (moderate distress, stable vitals, prompt evaluation)\n"
        "4 = Less Urgent (mild symptoms, stable)\n"
        "5 = Non-Urgent (minor/chronic complaint, completely stable)\n\n"
        "Missing values mean unknown, not normal. Interpret pain in clinical context.\n"
        "Respond ONLY in the exact format:\nKTAS: X\n"
        "where X is a single digit from 1 to 5.\n\n"
    )
    if modo == "0_shot":
        bloque_ej = ""
    elif modo == "intra_dominio_3shot":
        ejs = pool_ejemplos[row['dominio']][:3]
        lista = "\n---\n".join(formatear_paciente(e, True) for e in ejs)
        bloque_ej = f"Reference Examples (Same Clinical Area):\n{lista}\n\n"
    elif modo == "cruzado_3shot":
        ejs = pool_ejemplos[DOMINIO_CRUZADO[row['dominio']]][:3]
        lista = "\n---\n".join(formatear_paciente(e, True) for e in ejs)
        bloque_ej = f"Reference Examples (Different Clinical Area):\n{lista}\n\n"

    return base + bloque_ej + "Classify this patient:\n" + formatear_paciente(row, False) + "\nKTAS:"

def predecir_local(prompt):
    payload = {
        "model": MODELO_OLLAMA,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 16}
    }
    r = requests.post(URL_OLLAMA, json=payload, timeout=60)
    r.raise_for_status()
    txt = r.json().get("response", "").strip()
    m = re.search(r'\b([1-5])\b', txt)
    return int(m.group(1)) if m else 3

resultados = []
for modo in ["0_shot", "intra_dominio_3shot", "cruzado_3shot"]:
    t0 = time.time()
    preds = [
        predecir_local(construir_prompt(row, modo))
        for _, row in tqdm(df_test.iterrows(), total=len(df_test), desc=f"{NOMBRE_CORTO} [{modo}]")
    ]
    elapsed = time.time() - t0
    df_eval = df_gt.copy()
    df_eval['pred'] = preds
    df_eval['modo'] = modo
    df_eval['modelo'] = NOMBRE_CORTO
    resultados.append(df_eval)

    acc = accuracy_score(df_eval['KTAS_expert'], df_eval['pred'])
    acc_1 = (abs(df_eval['KTAS_expert'] - df_eval['pred']) <= 1).mean()
    qwk = cohen_kappa_score(df_eval['KTAS_expert'], df_eval['pred'], weights='quadratic')
    sub = (df_eval['pred'] > df_eval['KTAS_expert']).mean()
    sobre = (df_eval['pred'] < df_eval['KTAS_expert']).mean()

    print(f"\n>>> {NOMBRE_CORTO} | {modo} ({elapsed:.1f}s)")
    print(f"    Global  -> Acc: {acc:.2%} | Acc ±1: {acc_1:.2%} | QWK: {qwk:.3f} | Sub: {sub:.2%} | Sobre: {sobre:.2%}")
    for dom, grp in df_eval.groupby('dominio'):
        print(f"    Dominio [{dom:14s}] -> Acc: {accuracy_score(grp['KTAS_expert'], grp['pred']):.2%}")
    for nlp_t, grp in df_eval.groupby('complejidad_nlp'):
        print(f"    NLP     [{nlp_t:14s}] -> Acc: {accuracy_score(grp['KTAS_expert'], grp['pred']):.2%}")

pd.concat(resultados).to_csv("resultados_gemma3_4b.csv", index=False)
print("\nGuardado en 'resultados_gemma3_4b.csv'")
