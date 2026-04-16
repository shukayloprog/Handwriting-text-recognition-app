from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from dataset import decode
from model import CRNN
from postprocess import correct_text
from predict import load_model, preprocess_word, segment_words_from_array

MODEL_PATH = Path(__file__).parent / "models" / "best_model.pth"
IMG_HEIGHT = 64
IMG_WIDTH = 256

app = FastAPI(title="Handwriting Recognition API")

model: CRNN | None = None


@app.on_event("startup")
def startup():
    global model
    if not MODEL_PATH.exists():
        return
    model = load_model(MODEL_PATH)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/recognize")
async def recognize(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")

    data = await file.read()
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise HTTPException(status_code=400, detail="Не удалось декодировать изображение")

    lines = segment_words_from_array(img)

    if not lines:
        return JSONResponse({"text": ""})

    line_texts: list[str] = []
    with torch.no_grad():
        for line_words in lines:
            recognized: list[tuple[str, float]] = []
            for word_img in line_words:
                tensor = preprocess_word(word_img, IMG_HEIGHT, IMG_WIDTH)
                output = model(tensor)
                log_probs = F.log_softmax(output, dim=2)
                probs = log_probs.squeeze(1)                   # [T, num_classes]
                indices = probs.argmax(dim=1).tolist()
                word = decode(indices)
                confidence = probs.max(dim=1).values.exp().mean().item()
                if word.strip():
                    recognized.append((word, confidence))
            if recognized:
                line_texts.append(correct_text(recognized))

    text = "\n".join(line_texts)
    return JSONResponse({"text": text})
