
import os
import json
import time
import numpy as np
import onnxruntime as ort
from pathlib import Path

BASE = Path(__file__).resolve().parent
ruta_modelo = BASE / os.environ.get("MODELO", "modelo_int8.onnx")
with open(BASE / "presupuesto.json") as archivo:
    presupuesto = json.load(archivo)
with np.load(BASE / "test_clase2.npz") as datos:
    x_test = datos["x_test"]
    y_test = datos["y_test"]

sesion = ort.InferenceSession(str(ruta_modelo), providers=["CPUExecutionProvider"])
entrada = sesion.get_inputs()[0].name

def predecir(x):
    return sesion.run(None, {entrada: x.astype(np.float32)})[0]

def test_exactitud():
    predicciones = predecir(x_test).argmax(axis=1)
    exactitud = float((predicciones == y_test).mean())
    print(f"Exactitud: {exactitud * 100:.2f} %")
    assert exactitud >= presupuesto["exactitud_minima"], ("El modelo no cumple la exactitud mínima")

def test_tamano():
    tamano = ruta_modelo.stat().st_size / 1e6
    print(f"Tamaño: {tamano:.4f} MB")
    assert tamano <= presupuesto["tamano_maximo_mb"], ("El modelo supera el tamaño máximo")

def test_latencia():
    muestra = x_test[:1]
    promedios = []
    for _ in range(3):
        for _ in range(30):
            predecir(muestra)
        tiempos = []

        for _ in range(300):
            inicio = time.perf_counter()
            predecir(muestra)
            tiempos.append((time.perf_counter() - inicio) * 1000)

        promedios.append(np.mean(tiempos))
    latencia = float(np.mean(promedios))
    print(f"Latencia: {latencia:.3f} ms")
    assert latencia <= presupuesto["latencia_maxima_ms"], ("El modelo supera la latencia máxima")