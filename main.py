# FastAPI_kyrgyz_passport_verifier_v7.py
# Refactored by "Hacker" - v7: "Gray Zone" Matching for Headwear support
#
# Changes v7:
# - Changed Face Verification logic to support "Weak Matches".
# - Introduces STICT and WEAK thresholds to handle occlusions (like hats).
# - Returns a descriptive 'status' instead of just boolean 'match'.

import os
import io
import re
import cv2
import base64
import shutil
import asyncio
import logging
import tempfile
import traceback
import subprocess
import numpy as np
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel
from typing import Optional, Dict, Any, List, Tuple
from fastapi.concurrency import run_in_threadpool
from fastapi import FastAPI, File, UploadFile, HTTPException

# Image processing
import pytesseract
from passporteye import read_mrz
from PIL import Image, ImageChops, ImageEnhance, ImageFile, ExifTags

# AI / ML
import insightface
from insightface.app import FaceAnalysis

# --- ХАК ДЛЯ TESSERACT ---
# Запрещаем Tesseract'у плодить потоки внутри одного вызова. 
# Это спасает сервер от зависаний при конкурентных запросах.
os.environ['OMP_THREAD_LIMIT'] = '1'
os.environ['TESSDATA_PREFIX'] = '/usr/share/tesseract-ocr/5/tessdata' # опционально, если пути слетают

# --- CONFIG V7 ---
VERBOSE_LOGGING = True  
MAX_FILE_SIZE = 15 * 1024 * 1024 
ML_IMAGE_MAX_SIZE = 1280

# НОВЫЕ ПОРОГИ ДЛЯ v7
THRESHOLD_STRICT = 0.60  # Идеальное совпадение (как раньше)
THRESHOLD_WEAK = 0.75    # "Серая зона" - шапки, плохой свет, старость. Выше этого - точно не тот человек.

log_level = logging.DEBUG if VERBOSE_LOGGING else logging.INFO
logging.basicConfig(
    level=log_level,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

ImageFile.LOAD_TRUNCATED_IMAGES = True

app = FastAPI(title="Kyrgyz Passport Verifier (v7 Gray Zone)")

# --- ML INIT ---
logger.info(">>> Init InsightFace (Buffalo_S)...")
FACE_ANALYZER = None
try:
    FACE_ANALYZER = FaceAnalysis(name="buffalo_s", providers=["CPUExecutionProvider"], root="./models")
    FACE_ANALYZER.prepare(ctx_id=-1, det_size=(640, 640))
    logger.info(">>> InsightFace READY.")
except Exception as e:
    logger.error(f"FATAL: InsightFace Error: {e}")

# --- UTILS (Same as v6) ---
def log_debug(msg: str):
    if VERBOSE_LOGGING: logger.debug(msg)

def pil_to_cv2(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

def cv2_to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))

def resize_for_ml(img: Image.Image, max_size: int = ML_IMAGE_MAX_SIZE) -> Image.Image:
    w, h = img.size
    if max(w, h) > max_size:
        ratio = max_size / max(w, h)
        new_w, new_h = int(w * ratio), int(h * ratio)
        return img.resize((new_w, new_h), Image.LANCZOS)
    return img

def load_imagefile(upload: UploadFile) -> Image.Image:
    try:
        contents = upload.file.read()
        if len(contents) > MAX_FILE_SIZE: raise HTTPException(status_code=413, detail="File too large")
        img = Image.open(io.BytesIO(contents)).convert('RGB')
        try:
            exif = img.getexif()
            orientation = exif.get(274)
            if orientation == 3: img = img.rotate(180, expand=True)
            elif orientation == 6: img = img.rotate(270, expand=True)
            elif orientation == 8: img = img.rotate(90, expand=True)
        except: pass
        return img
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Bad Image: {e}")

def rotate_cv2_image(image: np.ndarray, angle: int) -> np.ndarray:
    if angle == 0: return image
    if angle == 90: return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    elif angle == 180: return cv2.rotate(image, cv2.ROTATE_180)
    elif angle == 270: return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image

# --- LOGIC (Same as v6) ---
def process_mrz_robust(img: Image.Image) -> Tuple[Dict[str, Any], Optional[Image.Image]]:
    img_small = resize_for_ml(img)
    cv_base = pil_to_cv2(img_small)
    angles = [0, 90, 270, 180]
    for angle in angles:
        rotated_cv = rotate_cv2_image(cv_base, angle)
        bio = io.BytesIO()
        Image.fromarray(cv2.cvtColor(rotated_cv, cv2.COLOR_BGR2RGB)).save(bio, format='JPEG')
        bio.seek(0)
        mrz = read_mrz(bio)
        if mrz is None:
            gray = cv2.cvtColor(rotated_cv, cv2.COLOR_BGR2GRAY)
            binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 13, 5)
            bio2 = io.BytesIO()
            Image.fromarray(binary).save(bio2, format='JPEG')
            bio2.seek(0)
            mrz = read_mrz(bio2)
        if mrz is not None:
            data = mrz.to_dict()
            if data.get('country') == 'KGZ' or data.get('valid_score', 0) > 30:
                log_debug(f"MRZ FOUND at {angle} deg!")
                data['found'] = True
                data['rotation_used'] = angle
                full_cv = pil_to_cv2(img)
                full_rotated = rotate_cv2_image(full_cv, angle)
                return data, cv2_to_pil(full_rotated)
    return {'found': False}, None

def get_face_embedding_robust(img: Image.Image) -> Optional[np.ndarray]:
    if FACE_ANALYZER is None: return None
    img = resize_for_ml(img, max_size=1280)
    cv_img = pil_to_cv2(img)
    angles = [0, 90, 270, 180]
    best_face = None
    best_score = 0.0
    for angle in angles:
        rotated = rotate_cv2_image(cv_img, angle)
        try:
            faces = FACE_ANALYZER.get(rotated)
            if faces:
                face = sorted(faces, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]), reverse=True)[0]
                if face.det_score > 0.8: return face.embedding
                if face.det_score > best_score:
                    best_score = face.det_score
                    best_face = face
        except Exception: continue
    if best_face is not None: return best_face.embedding
    return None

def extract_inn_smart(ocr_text: str, mrz_data: Dict[str, Any]) -> Dict[str, Any]:
    candidates = []
    if mrz_data.get('found'):
        for field in ['optional1', 'number', 'optional2']:
            val = mrz_data.get(field, '').replace('<', '').strip()
            full_matches = re.findall(r'((?:1|2)\d{13})', val)
            for fm in full_matches: candidates.append((fm, "MRZ_Fuzzy"))
    text_matches = re.findall(r"\b(1|2)(\d{13})\b", ocr_text)
    for m in text_matches: candidates.append((m[0] + m[1], "OCR"))
    log_debug(f"INN Candidates: {candidates}")
    for inn, src in candidates:
        if len(inn) == 14 and inn[0] in ('1', '2'):
            try:
                year = int(inn[5:9])
                if 1900 < year <= datetime.now().year + 1: return {"value": inn, "is_valid": True, "source": src}
            except: pass
    return {"value": candidates[0][0] if candidates else None, "is_valid": False, "source": "BestGuess"}

def compute_ela(img: Image.Image) -> Dict[str, Any]:
    try:
        img_small = resize_for_ml(img, 1024)
        bio = io.BytesIO()
        img_small.save(bio, format='JPEG', quality=90)
        bio.seek(0)
        recompressed = Image.open(bio).convert('RGB')
        ela_im = ImageChops.difference(img_small, recompressed)
        extrema = ela_im.getextrema()
        max_diff = max([e[1] for e in extrema])
        scale = 255.0 / max_diff if max_diff != 0 else 1
        ela_im = ImageEnhance.Brightness(ela_im).enhance(scale)
        arr = np.array(ela_im.convert('L'), dtype=np.float32)
        score_norm = float(np.mean(arr))
        return {'score_normalized': score_norm}
    except: return {'score_normalized': 0.0}

# --- ENDPOINT V7 ---
class VerifyResult(BaseModel):
    mrz: Dict[str, Any]
    inn: Dict[str, Any]
    # Изменили структуру ответа для лица
    face_verification: Dict[str, Any] 
    ela_check: Dict[str, Any]
    meta: Dict[str, Any]

@app.post('/verify/', response_model=VerifyResult)
async def verify_passport(
    passport_front: UploadFile = File(...), 
    passport_back: UploadFile = File(...),
    selfie: UploadFile = File(...)
):
    start_time = datetime.now()
    logger.info(f"--- START V7 (Gray Zone Matching) ---")
    
    try:
        t_f = run_in_threadpool(load_imagefile, passport_front)
        t_b = run_in_threadpool(load_imagefile, passport_back)
        t_s = run_in_threadpool(load_imagefile, selfie)
        f_img, b_img, s_img = await asyncio.gather(t_f, t_b, t_s)
    except Exception:
        raise HTTPException(status_code=400, detail="Image loading failed")

    ela_task = run_in_threadpool(compute_ela, f_img)
    face_doc_task = run_in_threadpool(get_face_embedding_robust, f_img)
    face_selfie_task = run_in_threadpool(get_face_embedding_robust, s_img)
    mrz_task = run_in_threadpool(process_mrz_robust, b_img)

    ela_res, f_doc, f_selfie, (mrz_res, rotated_back_img) = await asyncio.gather(
        ela_task, face_doc_task, face_selfie_task, mrz_task
    )

    ocr_img = rotated_back_img if rotated_back_img else b_img
    ocr_img = resize_for_ml(ocr_img, max_size=2000) 
    custom_config = r'--oem 3 --psm 6'
    #ocr_text = await run_in_threadpool(pytesseract.image_to_string, ocr_img, lang='kir+rus+eng', config=custom_config)
    # --- БЕЗОПАСНЫЙ ЗАПУСК TESSERACT ---
    try:
        # Ставим жесткий таймаут (например, 15 секунд). 
        # Если за 15 секунд не смог прочитать - значит там каша, убиваем процесс.
        ocr_text = await run_in_threadpool(
            pytesseract.image_to_string, 
            ocr_img, 
            lang='kir+rus+eng', 
            config=custom_config,
            timeout=15  # <--- Магия здесь
        )
    except RuntimeError as e:
        # pytesseract кидает RuntimeError, если срабатывает timeout
        logger.error(f"Tesseract timeout or crashed: {e}")
        ocr_text = ""
    except Exception as e:
        logger.error(f"Unknown OCR error: {e}")
        ocr_text = ""

    # --- НОВАЯ ЛОГИКА СРАВНЕНИЯ ЛИЦ (V7) ---
    # Теперь возвращаем не просто match: bool, а статус
    face_verdict = {
        "match": False, # Оставляем для совместимости, будет True если status != NO_MATCH
        "status": "NOT_FOUND", 
        "score": 1.0, 
        "error": None,
        "thresholds": {"strict": THRESHOLD_STRICT, "weak": THRESHOLD_WEAK}
    }
    
    if f_doc is not None and f_selfie is not None:
        sim = np.dot(f_doc, f_selfie) / (np.linalg.norm(f_doc) * np.linalg.norm(f_selfie))
        dist = float(1.0 - sim)
        face_verdict["score"] = dist
        
        if dist <= THRESHOLD_STRICT:
            face_verdict["status"] = "STRONG_MATCH"
            face_verdict["match"] = True
        elif dist <= THRESHOLD_WEAK:
            # Сюда попадут люди в шапках, очках или с плохим селфи
            face_verdict["status"] = "WEAK_MATCH_OCCLUSION"
            face_verdict["match"] = True # Считаем за совпадение, но с оговоркой в статусе
        else:
            face_verdict["status"] = "NO_MATCH"
            face_verdict["match"] = False
            
        logger.info(f"Face Verdict: {face_verdict['status']} (Score: {dist:.4f})")
    else:
        face_verdict["error"] = "Face not found (even after rotation)"
        face_verdict["status"] = "NOT_FOUND"

    inn_res = extract_inn_smart(ocr_text, mrz_res)
    
    duration = (datetime.now() - start_time).total_seconds()
    logger.info(f"--- DONE. Time: {duration:.2f}s ---")

    return VerifyResult(
        mrz=mrz_res,
        inn=inn_res,
        face_verification=face_verdict,
        ela_check=ela_res,
        meta={"processing_time_seconds": duration, "mode": "v7_gray_zone"}
    )

# --- DOCX to PDF Conversion Module ---

class ConvertResult(BaseModel):
    # Исправил синтаксис Pydantic (были запятые вместо двоеточий/типов)
    docx_base64: str
    pdf_base64: str

def execute_libreoffice_conversion(input_path: str, output_dir: str):
    """
    Блокирующая функция конвертации.
    Запускается в ThreadPool, чтобы не тормозить FastAPI.
    """
    # --headless: запуск без GUI (обязательно для сервера)
    # --outdir: явно указываем куда класть PDF
    command = [
        "soffice", 
        "--headless", 
        "--convert-to", "pdf", 
        "--outdir", output_dir, 
        input_path
    ]
    
    try:
        # subprocess безопаснее и надежнее os.system
        subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as e:
        logger.error(f"LibreOffice failed: {e.stderr.decode()}")
        raise HTTPException(status_code=500, detail="Conversion failed internally")

@app.post('/convert/', response_model=ConvertResult)
async def convert_doc_to_pdf(
    file: UploadFile = File(...)
):
    # 1. Создаем временную директорию для работы
    # Это безопаснее, чем просто кидать в /tmp, так как исключает конфликты имен
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        
        # Генерируем пути
        input_filename = f"input_{file.filename}"
        input_file_path = tmp_path / input_filename
        
        # 2. Сохраняем загруженный файл на диск (LibreOffice нужен реальный файл)
        # В FastAPI файл может висеть в памяти, поэтому пишем его явно.
        with open(input_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # 3. Читаем исходник в Base64 (раз уж это требуется в ответе)
        with open(input_file_path, "rb") as f:
            docx_b64 = base64.b64encode(f.read()).decode('utf-8')

        # 4. Запускаем LibreOffice
        # Важно! Это тяжелая операция, запускаем в run_in_threadpool
        await run_in_threadpool(
            execute_libreoffice_conversion, 
            str(input_file_path), 
            str(tmp_path)
        )
        
        # 5. Ищем результат
        # LibreOffice сохраняет с тем же именем, но расширением .pdf
        pdf_filename = input_path = Path(input_filename).with_suffix('.pdf')
        pdf_file_path = tmp_path / pdf_filename
        
        if not pdf_file_path.exists():
             raise HTTPException(status_code=500, detail="PDF output not found after conversion")

        # 6. Читаем результат в Base64
        with open(pdf_file_path, "rb") as f:
            pdf_b64 = base64.b64encode(f.read()).decode('utf-8')

        # 7. TempDirectory удалится сама автоматически при выходе из with
        
        return ConvertResult(
            docx_base64=docx_b64,
            pdf_base64=pdf_b64
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
