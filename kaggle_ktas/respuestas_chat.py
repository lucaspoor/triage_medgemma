import re
from collections import Counter
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score

df_gt = pd.read_csv("ktas_ground_truth_90.csv")

with open("respuestas_chat.txt", encoding="utf-8") as f:
    contenido = f.read()

secciones = re.split(r'===\s*(0_shot|intra_dominio_3shot|cruzado_3shot)\s*===', contenido)
bloques = {secciones[i]: secciones[i + 1] for i in range(1, len(secciones), 2)}

resultados = []
for modo in ["0_shot", "intra_dominio_3shot", "cruzado_3shot"]:
    texto = bloques.get(modo, "")
    pares = re.findall(r'ID\s*(\d+)\s*[:\-]\s*([1-5])', texto, re.IGNORECASE)

    if not pares:
        raise ValueError(f"La sección '{modo}' está vacía en respuestas_chat.txt")

    ids_lista = [int(idx) for idx, _ in pares]
    duplicados = [k for k, v in Counter(ids_lista).items() if v > 1]
    mapa = {int(idx): int(val) for idx, val in pares}
    faltantes = sorted(set(range(len(df_gt))) - set(mapa.keys()))

    if duplicados or faltantes:
        raise ValueError(f"Error en '{modo}' -> Faltantes: {faltantes} | Duplicados: {duplicados}")

    df_eval = df_gt.copy()
    df_eval['pred'] = [mapa[i] for i in range(len(df_gt))]
    df_eval['modo'] = modo
    df_eval['modelo'] = "chatgpt_nube"
    resultados.append(df_eval)

df_final = pd.concat(resultados, ignore_index=True)
df_final.to_csv("resultados_chatgpt_nube.csv", index=False)

print("Archivo 'resultados_chatgpt_nube.csv' generado correctamente.")
print("\nDistribución de predicciones de ChatGPT por modo:")
print(pd.crosstab(df_final['modo'], df_final['pred']))
