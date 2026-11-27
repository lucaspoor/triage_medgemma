import os
import re
import json
import time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import accuracy_score, cohen_kappa_score
from google import genai
from google.genai import types

api_key = os.environ.get("GEMINI_API_KEY", "").strip()
if not api_key:
    raise RuntimeError("Falta GEMINI_API_KEY. Ejecuta: export GEMINI_API_KEY='tu_clave'")

client = genai.Client(api_key=api_key)
NOMBRE_CORTO = "gemini_nube"

# 1. Descubrir modelos activos en tu API Key y probar con reintentos ante 503
candidatos = ["gemini-3.7-flash", "gemini-2.5-flash", "gemini-3.1-flash-lite", "gemma-4-31b-it"]
try:
    for m in client.models.list():
        nombre = m.name.replace("models/", "")
        acciones = getattr(m, "supported_actions", []) or []
        if "gemini" in nombre and "generateContent" in acciones:
            if not any(x in nombre for x in ["embedding", "imagen", "veo", "tts", "audio", "robotics"]):
                if nombre not in candidatos:
                    candidatos.append(nombre)
except Exception:
    pass

candidatos.sort(key=lambda x: (0 if "3.8-flash" in x else 1 if "flash" in x else 2))

MODELO_NUBE = None
for cand in candidatos[:6]:
    for intento in range(4):
        try:
            test_r = client.models.generate_content(
                model=cand,
                contents="Reply ONLY with: KTAS: 2",
                config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=256)
            )
            if test_r.text and re.search(r'\b([1-5])\b', test_r.text):
                MODELO_NUBE = cand
                print(f"Modelo nube verificado: {MODELO_NUBE} -> '{test_r.text.strip()}'")
                break
        except Exception as e:
            msg = str(e)
            if any(k in msg for k in ["503", "429", "UNAVAILABLE", "overloaded"]):
                espera = 4 * (intento + 1)
                print(f"[{cand}] Saturado (intento {intento+1}/4), reintentando en {espera}s...")
                time.sleep(espera)
            else:
                print(f"[{cand}] Descartado: {msg[:80]}")
                break
    if MODELO_NUBE:
        break

if not MODELO_NUBE:
    raise RuntimeError("Todos los modelos candidatos están saturados (503). Reintenta en 60 segundos.")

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

def predecir_nube(prompt):
    for intento in range(6):
        try:
            resp = client.models.generate_content(
                model=MODELO_NUBE,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=1024
                )
            )
            txt = (resp.text or "").strip()
            m = re.search(r'\b([1-5])\b', txt)
            if m:
                return int(m.group(1)), True
        except Exception as e:
            msg = str(e)
            if any(k in msg for k in ["503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED"]):
                time.sleep(3 * (intento + 1))
            else:
                time.sleep(1.5)
    return 3, False

resultados = []
for modo in ["0_shot", "intra_dominio_3shot", "cruzado_3shot"]:
    t0 = time.time()
    prompts = [construir_prompt(row, modo) for _, row in df_test.iterrows()]
    with ThreadPoolExecutor(max_workers=3) as ex:
        salidas = list(tqdm(ex.map(predecir_nube, prompts), total=len(prompts), desc=f"{NOMBRE_CORTO} [{modo}]"))

    preds = [s[0] for s in salidas]
    validos = sum(1 for s in salidas if s[1])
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

    print(f"\n>>> {NOMBRE_CORTO} | {modo} ({elapsed:.1f}s | Respuestas válidas: {validos}/90)")
    print(f"    Global -> Acc: {acc:.2%} | Acc ±1: {acc_1:.2%} | QWK: {qwk:.3f} | Sub: {sub:.2%} | Sobre: {sobre:.2%}")
    for dom, grp in df_eval.groupby('dominio'):
        print(f"    Dominio [{dom:14s}] -> Acc: {accuracy_score(grp['KTAS_expert'], grp['pred']):.2%}")
    for nlp_t, grp in df_eval.groupby('complejidad_nlp'):
        print(f"    NLP     [{nlp_t:14s}] -> Acc: {accuracy_score(grp['KTAS_expert'], grp['pred']):.2%}")

pd.concat(resultados).to_csv(f"resultados_{NOMBRE_CORTO}.csv", index=False)
print(f"\nGuardado en 'resultados_{NOMBRE_CORTO}.csv'")
