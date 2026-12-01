import io
import time
import numpy as np
import onnxruntime as ort

from pathlib import Path
from PIL import Image, ImageOps
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse

app = FastAPI(title="Clasificador de ropa CNN")

CLASES = ["zapatilla", "camisas", "pantalon", "polera", "poleron"]
BASE = Path(__file__).resolve().parent

opciones = ort.SessionOptions()
opciones.intra_op_num_threads = 1
opciones.inter_op_num_threads = 1

sesion = ort.InferenceSession(
    str(BASE / "modelo_int8.onnx"),
    sess_options=opciones,
    providers=["CPUExecutionProvider"]
)

entrada = sesion.get_inputs()[0].name


@app.get("/health")
def health():
    return {
        "estado": "disponible",
        "modelo": "modelo_int8.onnx"
    }


@app.post("/predecir")
def predecir(archivo: UploadFile = File(...)):
    contenido = archivo.file.read(5 * 1024 * 1024 + 1)

    if len(contenido) > 5 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="La imagen supera los 5 MB"
        )

    try:
        with Image.open(io.BytesIO(contenido)) as img:
            imagen = ImageOps.exif_transpose(img)
            imagen = imagen.convert("RGB")
            imagen = ImageOps.pad(
                imagen,
                (128, 128),
                method=Image.Resampling.LANCZOS,
                color=(255, 255, 255)
            )

        x = np.asarray(imagen, dtype=np.float32) / 255.0
        x = np.expand_dims(x, axis=0)

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Imagen no válida"
        )

    inicio = time.perf_counter()
    probabilidades = sesion.run(None, {entrada: x})[0][0]
    latencia = (time.perf_counter() - inicio) * 1000
    indice = int(np.argmax(probabilidades))

    return {
        "categoria": CLASES[indice],
        "confianza": round(float(probabilidades[indice]) * 100, 2),
        "latencia_ms": round(latencia, 3)
    }


@app.get("/", response_class=HTMLResponse)
def inicio():
    return """
<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Clasificador de ropa</title>
    <style>
        * {
            box-sizing: border-box;
        }

        body {
            margin: 0;
            font-family: Arial, sans-serif;
            background: #f1f5f9;
            color: #1e293b;
        }

        header {
            background: #0f172a;
            color: white;
            padding: 20px;
            text-align: center;
        }

        main {
            max-width: 650px;
            margin: 35px auto;
            padding: 25px;
            background: white;
            border-radius: 12px;
            box-shadow: 0 4px 15px #00000010;
        }

        h1, h2 {
            margin-top: 0;
        }

        .subtitulo {
            color: #64748b;
        }

        .carga {
            border: 2px dashed #cbd5e1;
            border-radius: 8px;
            padding: 25px;
            text-align: center;
            margin: 25px 0;
        }

        input {
            max-width: 100%;
        }

        #vista {
            display: none;
            width: 100%;
            max-height: 300px;
            object-fit: contain;
            margin-top: 20px;
        }

        button {
            width: 100%;
            background: #2563eb;
            color: white;
            border: none;
            padding: 14px;
            font-size: 16px;
            border-radius: 7px;
            cursor: pointer;
        }

        button:hover {
            background: #1d4ed8;
        }

        button:disabled {
            background: #94a3b8;
            cursor: wait;
        }

        #resultado {
            display: none;
            background: #f1f5f9;
            padding: 20px;
            border-radius: 8px;
            margin-top: 25px;
        }

        #categoria {
            font-size: 28px;
            color: #2563eb;
            text-transform: capitalize;
            font-weight: bold;
        }

        #mensaje {
            text-align: center;
            color: #dc2626;
        }

        footer {
            text-align: center;
            font-size: 13px;
            color: #64748b;
            padding: 20px;
        }

        a {
            color: #2563eb;
        }

        @media (max-width: 700px) {
            main {
                margin: 20px 12px;
            }
        }
    </style>
</head>
<body>

<header>
    <strong>Machine Learning - Evaluación N°4</strong>
</header>

<main>
    <h1>Clasificador de ropa</h1>

    <p class="subtitulo">
        Selecciona una imagen para identificar su categoría
        mediante el modelo CNN optimizado.
    </p>

    <div class="carga">
        <input type="file" id="archivo" accept="image/*">
        <img id="vista" alt="Vista previa de la imagen">
    </div>

    <button id="boton" onclick="clasificar()">
        Clasificar imagen
    </button>

    <p id="mensaje"></p>

    <div id="resultado">
        <h2>Resultado de la predicción</h2>

        <p>Categoría detectada:</p>
        <div id="categoria"></div>

        <p>
            Confianza:
            <strong id="confianza"></strong>
        </p>

        <p>
            Latencia de inferencia:
            <strong id="latencia"></strong>
        </p>
    </div>

    <p class="subtitulo">
        Categorías: zapatillas, camisas, pantalones,
        poleras y polerones.
    </p>
</main>

<footer>
    Modelo ONNX INT8 | FastAPI | ONNX Runtime
    <br><br>
    <a href="/health">Estado del servicio</a> |
    <a href="/docs">Documentación API</a>
</footer>

<script>
    const archivo = document.getElementById("archivo");
    const vista = document.getElementById("vista");
    const resultado = document.getElementById("resultado");
    const mensaje = document.getElementById("mensaje");
    const boton = document.getElementById("boton");
    let urlVista = null;

    archivo.addEventListener("change", () => {
        resultado.style.display = "none";
        mensaje.textContent = "";

        if (urlVista) {
            URL.revokeObjectURL(urlVista);
            urlVista = null;
        }

        if (archivo.files.length > 0) {
            urlVista = URL.createObjectURL(archivo.files[0]);
            vista.src = urlVista;
            vista.style.display = "block";
        } else {
            vista.removeAttribute("src");
            vista.style.display = "none";
        }
    });

    async function clasificar() {
        mensaje.textContent = "";
        resultado.style.display = "none";

        if (!archivo.files.length) {
            mensaje.textContent = "Selecciona una imagen.";
            return;
        }

        if (archivo.files[0].size > 5 * 1024 * 1024) {
            mensaje.textContent = "La imagen supera los 5 MB.";
            return;
        }

        const datos = new FormData();
        datos.append("archivo", archivo.files[0]);

        boton.disabled = true;
        archivo.disabled = true;
        boton.textContent = "Clasificando...";

        try {
            const respuesta = await fetch("/predecir", {
                method: "POST",
                body: datos
            });

            const data = await respuesta.json();

            if (!respuesta.ok) {
                throw new Error(data.detail || "Error en la solicitud");
            }

            document.getElementById("categoria").textContent =
                data.categoria;

            document.getElementById("confianza").textContent =
                data.confianza + " %";

            document.getElementById("latencia").textContent =
                data.latencia_ms + " ms";

            resultado.style.display = "block";

        } catch (error) {
            mensaje.textContent = error.message;
        } finally {
            boton.disabled = false;
            archivo.disabled = false;
            boton.textContent = "Clasificar imagen";
        }
    }
</script>

</body>
</html>
"""