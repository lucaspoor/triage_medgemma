import json
import pandas as pd

df_test = pd.read_csv("ktas_test_90.csv")
with open("ktas_pool_ejemplos.json", encoding="utf-8") as f:
    pool_ejemplos = json.load(f)

DOMINIO_CRUZADO = {
    'Cardiopulmonar': 'Trauma_MSK',
    'Abdominal_GI': 'Cardiopulmonar',
    'Trauma_MSK': 'Abdominal_GI'
}

BASE_PROMPT = (
    "You are performing retrospective ED triage using the 5-level KTAS scale:\n"
    "1 = Resuscitation (immediate life/limb threat, unresponsive)\n"
    "2 = Emergent (high risk, severe distress/vital instability, altered mental)\n"
    "3 = Urgent (moderate distress, stable vitals, prompt evaluation)\n"
    "4 = Less Urgent (mild symptoms, stable)\n"
    "5 = Non-Urgent (minor/chronic complaint, completely stable)\n\n"
    "Missing values mean unknown, not normal. Interpret pain in clinical context.\n\n"
)

INSTRUCCION_SALIDA = (
    "\nClassify every patient listed above. Respond ONLY with one line per patient "
    "in the exact format:\nID XX: Y\n"
    "where XX is the 2-digit patient ID and Y is a single digit from 1 to 5. "
    "Do not include explanations or extra text."
)

def formatear_paciente(row, incluir_respuesta=False, idx=None):
    age = f"{int(row['Age'])}y" if pd.notna(row['Age']) else "Unknown"
    bt = f"{row['BT']}" if pd.notna(row['BT']) else "Unknown"
    hr = f"{int(row['HR'])}" if pd.notna(row['HR']) else "Unknown"
    rr = f"{int(row['RR'])}" if pd.notna(row['RR']) else "Unknown"
    o2 = f"{int(row['Saturation'])}" if pd.notna(row['Saturation']) else "Unknown"
    sbp_ok = pd.notna(row['SBP']) and pd.notna(row['DBP'])
    bp = f"{int(row['SBP'])}/{int(row['DBP'])}" if sbp_ok else "Unknown"
    pain = f"{int(row['NRS_pain'])}/10" if pd.notna(row['NRS_pain']) else "Unknown"

    prefijo = f"[ID {idx:02d}]\n" if idx is not None else ""
    texto = (
        f"{prefijo}"
        f"Patient: {age} {row['sex_txt']} | Arrival: {row['arrival_txt']} | "
        f"Type: {row['injury_txt']}\n"
        f"Chief Complaint: {str(row['Chief_complain']).strip()}\n"
        f"Mental: {row['mental_txt']} | Pain: {pain}\n"
        f"Vitals: Temp {bt}C | HR {hr} | RR {rr} | SpO2 {o2}% | BP {bp}"
    )
    if incluir_respuesta:
        texto += f"\nKTAS: {int(row['KTAS_expert'])}"
    return texto

def guardar_archivo_modo(nombre_archivo, modo):
    bloques = []
    if modo == "0_shot":
        grupos = [("Bloque 1 (IDs 00-29)", df_test.iloc[0:30], None),
                  ("Bloque 2 (IDs 30-59)", df_test.iloc[30:60], None),
                  ("Bloque 3 (IDs 60-89)", df_test.iloc[60:90], None)]
    else:
        grupos = []
        for dom in ['Cardiopulmonar', 'Abdominal_GI', 'Trauma_MSK']:
            sub = df_test[df_test['dominio'] == dom]
            dom_ej = dom if modo == "intra_dominio_3shot" else DOMINIO_CRUZADO[dom]
            grupos.append((f"Dominio {dom} (30 pacientes)", sub, dom_ej))

    for titulo, sub_df, dom_ej in grupos:
        if dom_ej is None:
            bloque_ej = ""
        else:
            ejs = pool_ejemplos[dom_ej][:3]
            lista_ej = "\n---\n".join(formatear_paciente(e, True) for e in ejs)
            etiqueta = "Same Clinical Area" if modo == "intra_dominio_3shot" else "Different Clinical Area"
            bloque_ej = f"Reference Examples ({etiqueta}):\n{lista_ej}\n\n"

        pacientes_txt = "\n---\n".join(
            formatear_paciente(row, False, idx=int(idx)) for idx, row in sub_df.iterrows()
        )
        prompt_completo = (
            f"{'='*20} COPIAR DESDE AQUÍ ({titulo}) {'='*20}\n"
            f"{BASE_PROMPT}{bloque_ej}Patients to classify:\n{pacientes_txt}\n"
            f"{INSTRUCCION_SALIDA}\n"
            f"{'='*20} HASTA AQUÍ {'='*20}\n"
        )
        bloques.append(prompt_completo)

    with open(nombre_archivo, "w", encoding="utf-8") as f:
        f.write("\n\n".join(bloques))

guardar_archivo_modo("prompt_1_0shot.txt", "0_shot")
guardar_archivo_modo("prompt_2_intra.txt", "intra_dominio_3shot")
guardar_archivo_modo("prompt_3_cruzado.txt", "cruzado_3shot")

with open("respuestas_chat.txt", "w", encoding="utf-8") as f:
    f.write("=== 0_shot ===\n\n\n=== intra_dominio_3shot ===\n\n\n=== cruzado_3shot ===\n\n")

print("Archivos generados:")
print("1. prompt_1_0shot.txt   (3 mensajes para pegar en el chat)")
print("2. prompt_2_intra.txt   (3 mensajes para pegar en el chat)")
print("3. prompt_3_cruzado.txt (3 mensajes para pegar en el chat)")
print("4. respuestas_chat.txt  (plantilla vacía donde pegarás las respuestas)")
