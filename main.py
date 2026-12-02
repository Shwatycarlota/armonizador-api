import os 
import uuid
import glob
import shutil
import subprocess
import cv2 
import munpy as np
import music21 as m21
from fastapi import FastAPI , UploadFile, Form, HTTOException 

app = FastAPI(title = "API Armonizador de Partituras")

BASE_DIR = "trabajos"
os.makedirs(BASE_DIR, exist_ok = True)


OPCIONES_TEMPO{
    "1":("Lento", 50),
    "2":("Adagio", 66),
    "3":("Moderato", 100),
    "4":("Allegrato", 110),
    "5":("Presto", 170),
}

#-- FUNCIONES DE PROCESAMIENTO DE IMAGEN--#

def redimensionar_para_omr(imagen_cv: np.ndarray, ancho_objetivo: int = 2400) -> np.ndarray:
    alto, ancho = imagen_cv.shape[:2]
    if ancho >= ancho_objetivo:
        return imagen_cv
    factor_escala = ancho_objetivo / ancho
    nuevo_ancho = int(ancho * factor_escala)
    nuevo_alto = int(alto * factor_escala)
    return cv2.resize(imagen_cv, (nuevo_ancho, nuevo_alto), interpolation=cv2.INTER_CUBIC)

def preprocesar_partitura(imagen: np.ndarray):
    imagen = np.asarray(imagen)
    if imagen.dtype != np.uint8:
        imagen = np.clip(np.nan_to_num(imagen), 0, 255).astype(np.uint8)

    if imagen.ndim == 2:
        gris = imagen.copy()
    elif imagen.ndim == 3:
        if imagen.shape[2] == 4:
            alfa = imagen[:, :, 3:4].astype(np.float32) / 255.0
            color = imagen[:, :, :3].astype(np.float32)
            fondo = np.clip(color * alfa + 255 * (1 - alfa), 0, 255).astype(np.uint8)
            gris = cv2.cvtColor(fondo, cv2.COLOR_BGR2GRAY)
        elif imagen.shape[2] == 3:
            gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
        else:
            raise ValueError("Número de canales no compatible")
    else:
        raise ValueError("Formato de imagen no compatible")

    mejora = cv2.normalize(gris, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
    suaviza = cv2.GaussianBlur(mejora, (3, 3), 0)
    binaria = cv2.adaptiveThreshold(
        suaviza, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10
    )
    return gris, mejora, binaria

# --- ENDPOINT PRINCIPAL PARA ANDROID ---

@app.post("/api/armonizar")
async def procesar_partitura(
    imagen: UploadFile = File(...),
    opcion_tempo: str = Form("3")  # Por defecto Moderato (100 BPM)
):
    if opcion_tempo not in OPCIONES_TEMPO:
        raise HTTPException(status_code=400, detail="Opción de tempo inválida (use 1 a 5).")

    # Crear carpeta única por petición para evitar colisiones entre usuarios
    job_id = str(uuid.uuid4())
    job_dir = os.path.join(BASE_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)

    try:
        # 1. Guardar imagen recibida desde Android
        ruta_entrada = os.path.join(job_dir, imagen.filename)
        with open(ruta_entrada, "wb") as buffer:
            shutil.copyfileobj(imagen.file, buffer)

        img_cv = cv2.imread(ruta_entrada, cv2.IMREAD_UNCHANGED)
        if img_cv is None:
            raise HTTPException(status_code=400, detail="El archivo enviado no es una imagen válida.")

        # 2. Preprocesamiento y escalado OMR
        img_hd = redimensionar_para_omr(img_cv, ancho_objetivo=2400)
        _, mejora_hd, _ = preprocesar_partitura(img_hd)
        ruta_omr = os.path.join(job_dir, "partitura_omr.png")
        cv2.imwrite(ruta_omr, mejora_hd)

        # 3. Ejecutar Audiveris
        carpeta_xml = os.path.join(job_dir, "musicxml")
        os.makedirs(carpeta_xml, exist_ok=True)
        ejecutable = "/opt/audiveris/bin/Audiveris"
        
        comando = [ejecutable, "-batch", "-export", "-save", "-output", carpeta_xml, "--", ruta_omr]
        resultado = subprocess.run(comando, capture_output=True, text=True)

        if resultado.returncode != 0:
            raise HTTPException(status_code=500, detail=f"Error en Audiveris: {resultado.stderr[-500:]}")

        archivos_mxl = glob.glob(f"{carpeta_xml}/**/*.mxl", recursive=True) + \
                       glob.glob(f"{carpeta_xml}/**/*.xml", recursive=True)
        if not archivos_mxl:
            raise HTTPException(status_code=422, detail="No se pudo reconocer música en la imagen.")

        # 4. Análisis musical y ajuste de tempo con music21
        partitura = m21.converter.parse(archivos_mxl[0])
        
        nombre_tempo, bpm_usuario = OPCIONES_TEMPO[opcion_tempo]
        nuevo_tempo = m21.tempo.MetronomeMark(text=nombre_tempo, number=bpm_usuario)
        
        for elem in list(partitura.recurse().getElementsByClass(m21.tempo.MetronomeMark)):
            if elem.activeSite is not None:
                elem.activeSite.remove(elem)
        partitura.insert(0, nuevo_tempo)

        ruta_xml_final = os.path.join(job_dir, "partitura_armonizada.musicxml")
        partitura.write("musicxml", fp=ruta_xml_final)

        # 5. Análisis armónico y extracción de melodía
        tonalidad = partitura.analyze("key")
        partitura_acordes = partitura.chordify()
        acordes_detectados = list(partitura_acordes.recurse().getElementsByClass(m21.chord.Chord))

        analisis_armonico = []
        for acorde in acordes_detectados:
            if len(acorde.pitches) < 2:
                continue
            try:
                grado = m21.roman.romanNumeralFromChord(acorde, tonalidad)
                fig = grado.figure
                if fig.startswith(("i", "I")):
                    funcion = "Tónica"
                elif fig.startswith(("iv", "IV", "II", "ii")):
                    funcion = "Subdominante"
                elif fig.startswith(("v", "V", "VII", "vii")):
                    funcion = "Dominante"
                else:
                    funcion = "Otra función"

                analisis_armonico.append({
                    "tiempo": float(acorde.offset),
                    "notas": acorde.pitchNames,
                    "grado": fig,
                    "funcion": funcion
                })
            except Exception:
                continue

        notas_melodia = []
        if partitura.parts:
            for elem in partitura.parts[0].flatten().notesAndRests:
                if isinstance(elem, m21.note.Note):
                    notas_melodia.append({
                        "tipo": "nota",
                        "nota": elem.pitch.nameWithOctave,
                        "inicio": float(elem.offset),
                        "duracion": float(elem.quarterLength)
                    })
                elif isinstance(elem, m21.note.Rest):
                    notas_melodia.append({
                        "tipo": "silencio",
                        "inicio": float(elem.offset),
                        "duracion": float(elem.quarterLength)
                    })

        # 6. Devolver respuesta estructurada en JSON a Android
        return JSONResponse(content={
            "job_id": job_id,
            "tonalidad": str(tonalidad),
            "modo": tonalidad.mode,
            "tempo_aplicado": {"nombre": nombre_tempo, "bpm": bpm_usuario},
            "url_descarga_musicxml": f"/api/descargar/{job_id}",
            "analisis_armonico": analisis_armonico,
            "melodia": notas_melodia
        })

    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/descargar/{job_id}")
async def descargar_musicxml(job_id: str):
    ruta = os.path.join(BASE_DIR, job_id, "partitura_armonizada.musicxml")
    if not os.path.exists(ruta):
        raise HTTPException(status_code=404, detail="Archivo no encontrado.")
    return FileResponse(ruta, media_type="application/vnd.recordare.musicxml+xml", filename="partitura_armonizada.musicxml")
