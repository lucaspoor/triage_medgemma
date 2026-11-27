import pandas as pd
import requests
import json
import re
import time
from tqdm import tqdm
from sklearn.metrics import accuracy_score, cohen_kappa_score

# --- CONFIGURACIÓN ---
# Corrida 1: MedGemma-4B
# Corrida 2: cambia a "gemma3:4b" (o el otro modelo 4B que tengas en ollama list)
MODELO = "hf.co/bartowski/google_medgemma-4b-it-GGUF:Q4_K_M"
NOMBRE_CORTO = "medgemma_4b"
OLLAMA_URL = "http://localhost:11434/api/generate"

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

    target = "Classify this patient:\n" + formatear_paciente(row, False) + "\nKTAS:"
    return base + bloque_ej + target

def predecir(prompt):
    payload = {
        "model": MODELO,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 8, "num_ctx": 2048}
    }
    try:
        r = requests.post(OLLAMA_URL, json=payload, timeout=60).json()
        txt = r.get("response", "").strip()
        m = re.search(r'\b([1-5])\b', txt)
        return int(m.group(1)) if m else 3
    except Exception:
        return 3

# Línea base humana (Enfermero real vs Experto)
valid_rn = df_gt.dropna(subset=['KTAS_RN'])
if len(valid_rn) > 0:
    y_true_rn = valid_rn['KTAS_expert']
    y_pred_rn = valid_rn['KTAS_RN'].astype(int)
    acc_rn = accuracy_score(y_true_rn, y_pred_rn)
    acc1_rn = (abs(y_true_rn - y_pred_rn) <= 1).mean()
    qwk_rn = cohen_kappa_score(y_true_rn, y_pred_rn, weights='quadratic')
    sub_rn = (y_pred_rn > y_true_rn).mean()
    print(f"\n=== REFERENCIA HUMANA (Enfermero RN vs Experto, n={len(valid_rn)}) ===")
    print(f"    Acc: {acc_rn:.2%} | Acc ±1: {acc1_rn:.2%} | QWK: {qwk_rn:.3f} | Sub-triaje: {sub_rn:.2%}\n")

resultados = []
for modo in ["0_shot", "intra_dominio_3shot", "cruzado_3shot"]:
    t0 = time.time()
    preds = []
    for _, row in tqdm(df_test.iterrows(), total=len(df_test), desc=f"{NOMBRE_CORTO} [{modo}]"):
        preds.append(predecir(construir_prompt(row, modo)))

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
    print(f"    Global -> Acc: {acc:.2%} | Acc ±1: {acc_1:.2%} | QWK: {qwk:.3f} | Sub: {sub:.2%} | Sobre: {sobre:.2%}")
    for dom, grp in df_eval.groupby('dominio'):
        print(f"    Dominio [{dom:14s}] -> Acc: {accuracy_score(grp['KTAS_expert'], grp['pred']):.2%}")
    for nlp_t, grp in df_eval.groupby('complejidad_nlp'):
        print(f"    NLP     [{nlp_t:14s}] -> Acc: {accuracy_score(grp['KTAS_expert'], grp['pred']):.2%}")

pd.concat(resultados).to_csv(f"resultados_{NOMBRE_CORTO}.csv", index=False)
print(f"\nGuardado en 'resultados_{NOMBRE_CORTO}.csv'")
