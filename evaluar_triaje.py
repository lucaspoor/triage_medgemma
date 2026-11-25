import pandas as pd
import requests
import re
from tqdm import tqdm
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

# --- CONFIGURACIÓN ---
RUTA_ORIGINAL_CSV = "triage.csv"
RUTA_CSV_LIMPIO = "triage_sin_acuity.csv"
MODELO_OLLAMA = "hf.co/bartowski/google_medgemma-4b-it-GGUF:Q4_K_M"
OLLAMA_URL = "http://localhost:11434/api/generate"
N_MUESTRAS = 100

def preparar_datasets_blindados(ruta_original, n=100):
    """Separa los datos de entrada (sin acuity) de las etiquetas reales."""
    df = pd.read_csv(ruta_original)
    
    # Filtrar casos válidos
    df = df[df['acuity'].isin([1.0, 2.0, 3.0, 4.0, 5.0])].copy()
    df = df.dropna(subset=['chiefcomplaint'])
    df['acuity'] = df['acuity'].astype(int)
    
    # Tomar muestra
    muestra = df.sample(n=min(n, len(df)), random_state=42)
    
    # 1. Dataset de entrada para el modelo: eliminamos 'acuity' explícitamente
    columnas_entrada = [
        'subject_id', 'stay_id', 'temperature', 'heartrate',
        'resprate', 'o2sat', 'sbp', 'dbp', 'pain', 'chiefcomplaint'
    ]
    df_entrada = muestra[columnas_entrada].copy()
    df_entrada.to_csv(RUTA_CSV_LIMPIO, index=False)
    
    # 2. Diccionario de respuestas reales indexado por stay_id (solo para evaluación)
    respuestas_reales = dict(zip(muestra['stay_id'], muestra['acuity']))
    
    return df_entrada, respuestas_reales

def formatear_prompt(fila):
    """Construye el prompt usando únicamente las columnas sin acuity."""
    temp = f"{fila['temperature']}°F" if pd.notna(fila['temperature']) else "Not recorded"
    hr = f"{int(fila['heartrate'])} bpm" if pd.notna(fila['heartrate']) else "Not recorded"
    rr = f"{int(fila['resprate'])} rpm" if pd.notna(fila['resprate']) else "Not recorded"
    o2 = f"{fila['o2sat']}%" if pd.notna(fila['o2sat']) else "Not recorded"
    sbp = int(fila['sbp']) if pd.notna(fila['sbp']) else "N/A"
    dbp = int(fila['dbp']) if pd.notna(fila['dbp']) else "N/A"
    bp = f"{sbp}/{dbp} mmHg" if sbp != "N/A" else "Not recorded"
    pain = str(fila['pain']) if pd.notna(fila['pain']) else "Not recorded"
    complaint = str(fila['chiefcomplaint']).strip()

    return f"""You are performing retrospective research classification of emergency department records using ESI version 4. Predict the ESI category from the information supplied.

Use only the patient's data below. Missing or blank values mean unknown, not normal. Do not invent examination findings, medical history, age, test results, or treatments.

Apply the decision sequence in order:

Assess whether the presentation indicates a need for an immediate life-saving intervention. If so, assign ESI 1.

Otherwise, assess for a high-risk situation, acute confusion/lethargy/disorientation, or severe pain/distress warranting ESI 2. Normal vital signs do not by themselves exclude a high-risk presentation. A pain score of 7 or more does not automatically establish ESI 2; interpret it in context.

Only if ESI 1 and ESI 2 criteria are not identified, estimate the different ESI resource types expected to be needed for this presentation:
Two or more: provisional ESI 3.
One: ESI 4.
None: ESI 5.
Count resource types, not each individual laboratory test. History, physical examination, and prescriptions alone are not counted resources. Estimate needs without inventing results or assuming every possible test will be ordered.

For provisional ESI 3, review danger-zone vital signs and consider ESI 2 in context. Use age-appropriate criteria only when age is known. Do not assume an age that is not supplied.

Do not systematically favor higher or lower urgency. Select the single category best supported by the available information. This forced prediction does not establish that the record contains a complete clinical assessment.

Patient Triage Data:
Chief Complaint: {complaint}
Temperature (°F): {temp}
Heart Rate (beats/min): {hr}
Respiratory Rate (breaths/min): {rr}
SpO2 (%): {o2}
Blood Pressure (systolic/diastolic, mmHg): {bp}
Pain Score (0–10): {pain}

Respond ONLY in the exact format:
ESI: X
where X is a single digit from 1 to 5."""

def consultar_medgemma(prompt):
    payload = {
        "model": MODELO_OLLAMA,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_predict": 15,
            "num_ctx": 1024
        }
    }
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=60)
        resp.raise_for_status()
        texto = resp.json().get("response", "").strip()
        match = re.search(r'\b([1-5])\b', texto)
        if match:
            return int(match.group(1)), texto
        return None, texto
    except Exception as e:
        return None, f"ERROR: {e}"

def main():
    df_entrada, respuestas_reales = preparar_datasets_blindados(RUTA_ORIGINAL_CSV, N_MUESTRAS)
    print(f"CSV limpio guardado en '{RUTA_CSV_LIMPIO}' con columnas: {list(df_entrada.columns)}")
    
    reales = []
    predichos = []
    registros_detalle = []

    print("Evaluando casos en MedGemma...")
    for _, fila in tqdm(df_entrada.iterrows(), total=len(df_entrada)):
        stay_id = fila['stay_id']
        prompt = formatear_prompt(fila)
        prediccion, raw_resp = consultar_medgemma(prompt)
        
        if prediccion is not None:
            esi_real = respuestas_reales[stay_id]
            reales.append(esi_real)
            predichos.append(prediccion)
            registros_detalle.append({
                "stay_id": stay_id,
                "chiefcomplaint": fila['chiefcomplaint'],
                "esi_real": esi_real,
                "esi_predicho": prediccion
            })
        else:
            print(f"\n[Aviso] Respuesta no válida en stay_id {stay_id}: '{raw_resp}'")

    if not reales:
        print("No se obtuvieron predicciones válidas.")
        return

    # --- MÉTRICAS ---
    etiquetas = [1, 2, 3, 4, 5]
    acc_exacta = accuracy_score(reales, predichos)
    dentro_de_1 = sum(abs(r - p) <= 1 for r, p in zip(reales, predichos)) / len(reales)
    sub_triaje = sum(p > r for r, p in zip(reales, predichos)) / len(reales)

    print("\n" + "="*50)
    print("RESULTADOS DE EVALUACIÓN BASE (SIN ACUITY EN ENTRADA)")
    print("="*50)
    print(f"Casos evaluados           : {len(reales)} / {N_MUESTRAS}")
    print(f"Exactitud Exacta (Top-1)  : {acc_exacta:.2%}")
    print(f"Exactitud Clínica (±1 ESI): {dentro_de_1:.2%}")
    print(f"Tasa de Sub-triaje (Riesgo): {sub_triaje:.2%}")
    print("-" * 50)
    
    print("\nMATRIZ DE CONFUSIÓN (Filas = Real | Columnas = Predicho):")
    cm = confusion_matrix(reales, predichos, labels=etiquetas)
    print(pd.DataFrame(
        cm,
        index=[f"Real ESI {i}" for i in etiquetas],
        columns=[f"Pred ESI {i}" for i in etiquetas]
    ))
    
    print("\nREPORTE POR CLASE:")
    print(classification_report(reales, predichos, labels=etiquetas, zero_division=0))

    pd.DataFrame(registros_detalle).to_csv("resultados_baseline_medgemma.csv", index=False)
    print("Detalle guardado en 'resultados_baseline_medgemma.csv'.")

if __name__ == "__main__":
    main()
