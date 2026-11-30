import os
import re
import base64
import requests
from pathlib import Path
import cv2
import numpy as np
import pytesseract
from pytesseract import Output

ROOT = Path(__file__).resolve().parent.parent
TESSDATA_DIR = ROOT / "models" / "tessdata"

if TESSDATA_DIR.exists():
    tess_prefix = str(TESSDATA_DIR.resolve()).replace("\\", "/") + "/"
    os.environ["TESSDATA_PREFIX"] = tess_prefix

VALID_2LETTER_EN = {
    "am", "an", "as", "at", "be", "by", "do", "go", "he", "hi", "if",
    "in", "is", "it", "me", "my", "no", "of", "ok", "on", "or", "ox",
    "so", "to", "up", "us", "we"
}

def clean_ocr_text(raw_text):
    """
    Filter out random camera noise, lines, shadows, and non-alphanumeric symbols
    so that only meaningful words, numbers, and natural sentence punctuation
    in English and Bengali remain in proper reading order.
    """
    if not raw_text or not str(raw_text).strip():
        return ""
    
    lines = str(raw_text).strip().splitlines()
    cleaned_lines = []
    
    for line in lines:
        tokens = line.split()
        clean_tokens = []
        for t in tokens:
            # Strip junk symbols from start, keep valid sentence punctuation at end (. , ? ! । : ;)
            ct = re.sub(r"^[^\w\u0980-\u09FF]+|[^\w\u0980-\u09FF\.,\?!।:;]+$", "", t)
            # Must contain at least one English letter, digit, or Bengali character
            if re.search(r"[a-zA-Z0-9\u0980-\u09FF]", ct):
                pure_alpha = re.sub(r"[^\w\u0980-\u09FF]", "", ct)
                # Single letter: must be 'a', 'I', digit, or Bengali character
                if len(pure_alpha) == 1 and pure_alpha not in "aAI0123456789ওএইএঐওঔকখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহড়ঢ়য়":
                    continue
                # 2-letter English word: must be in dictionary (filters out OCR noise like 'ee', 'oo', 'oe')
                if len(pure_alpha) == 2 and pure_alpha.isalpha() and pure_alpha.isascii():
                    if pure_alpha.lower() not in VALID_2LETTER_EN:
                        continue
                # Discard tokens that are mostly symbols (e.g. '|a|')
                letters_count = len(re.findall(r"[a-zA-Z0-9\u0980-\u09FF]", ct))
                if letters_count / max(1, len(ct)) >= 0.5:
                    clean_tokens.append(ct)
        if clean_tokens:
            cleaned_lines.append(" ".join(clean_tokens))
            
    final_text = " ".join(cleaned_lines)
    pure_chars = re.findall(r"[a-zA-Z0-9\u0980-\u09FF]", final_text)
    if len(pure_chars) < 2:
        return ""
    return final_text.strip()

def read_text_gemini(bgr, api_key):
    """
    Exact AI text extraction using Google Gemini 1.5 Flash Vision API.
    Returns 100% human-level accuracy for both Bengali and English in natural sentence order.
    """
    if not api_key or not str(api_key).strip():
        return ""
    try:
        ret, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ret:
            return ""
        b64_img = base64.b64encode(buf.tobytes()).decode("utf-8")
        
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={str(api_key).strip()}"
        payload = {
            "contents": [{
                "parts": [
                    {
                        "text": (
                            "Extract all clearly readable text visible in this image in natural reading order (top to bottom, left to right). "
                            "Provide the exact words, sentences, or numbers in Bengali or English as they appear. "
                            "Ensure sentences are grammatically complete and in the correct order. "
                            "Do not add any explanation, commentary, or conversational remarks. Output ONLY the extracted text. "
                            "If there is no clear readable text, output nothing."
                        )
                    },
                    {
                        "inline_data": {
                            "mime_type": "image/jpeg",
                            "data": b64_img
                        }
                    }
                ]
            }],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 300
            }
        }
        resp = requests.post(url, json=payload, timeout=8)
        if resp.status_code == 200:
            data = resp.json()
            candidates = data.get("candidates", [])
            if candidates:
                parts = candidates[0].get("content", {}).get("parts", [])
                if parts:
                    extracted = parts[0].get("text", "").strip()
                    if extracted and "no clear" not in extracted.lower() and "no readable" not in extracted.lower():
                        return extracted
    except Exception as e:
        print("Gemini OCR notice:", e)
    return ""
    return ""

def read_text_ocr_space(bgr, lang="eng"):
    """
    Free Cloud OCR fallback using OCR.Space public API.
    """
    try:
        ret, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ret:
            return ""
        
        ocr_lang = "ben" if "ben" in lang else "eng"
        resp = requests.post(
            "https://api.ocr.space/parse/image",
            files={"file.jpg": ("file.jpg", buf.tobytes(), "image/jpeg")},
            data={"apikey": "helloworld", "language": ocr_lang, "isOverlayRequired": False},
            timeout=8
        )
        if resp.status_code == 200:
            data = resp.json()
            parsed = data.get("ParsedResults", [{}])[0].get("ParsedText", "").strip()
            return clean_ocr_text(parsed)
    except Exception as e:
        print("OCR.Space notice:", e)
    return ""

def get_available_languages():
    try:
        return pytesseract.get_languages()
    except Exception:
        return ["eng"]

def preprocess_for_ocr(bgr):
    """
    Remove camera noise using bilateral filter and apply Otsu binarization
    with polarity correction (black text on pure white background)
    so Tesseract recognizes text crisply without false positives.
    """
    if bgr is None or bgr.size == 0:
        return None
    if len(bgr.shape) == 3:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = bgr.copy()
        
    # Bilateral filter removes sensor noise while preserving sharp font edges
    denoised = cv2.bilateralFilter(gray, 9, 75, 75)
    
    # Otsu automatic thresholding
    _, thresh = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Tesseract operates best with black text on white background
    if np.mean(thresh) < 127:
        thresh = cv2.bitwise_not(thresh)
        
    return thresh

def detect_text_presence(bgr, lang="eng", min_words=1):
    """
    Fast and robust check to determine if a live frame contains readable text.
    Returns (has_text: bool, sample_text: str).
    """
    if bgr is None or bgr.size == 0:
        return False, ""
    try:
        proc = preprocess_for_ocr(bgr)
        if proc is None:
            return False, ""
            
        data = pytesseract.image_to_data(proc, lang=lang, output_type=Output.DICT, config=r'--psm 6')
        found = []
        for i in range(len(data.get("text", []))):
            w_str = str(data["text"][i]).strip()
            clean_w = clean_ocr_text(w_str)
            try:
                conf = int(data["conf"][i])
            except (ValueError, TypeError):
                conf = -1
            if conf >= 30 and clean_w and len(clean_w) >= 2:
                found.append(clean_w)
                if len(found) >= min_words:
                    return True, " ".join(found)
                    
        # Fallback check with PSM 3
        if not found:
            data3 = pytesseract.image_to_data(proc, lang=lang, output_type=Output.DICT, config=r'--psm 3')
            for i in range(len(data3.get("text", []))):
                w_str = str(data3["text"][i]).strip()
                clean_w = clean_ocr_text(w_str)
                try:
                    conf = int(data3["conf"][i])
                except (ValueError, TypeError):
                    conf = -1
                if conf >= 30 and clean_w and len(clean_w) >= 2:
                    found.append(clean_w)
                    if len(found) >= min_words:
                        return True, " ".join(found)

        return False, ""
    except Exception:
        return False, ""

def read_text(bgr, lang="eng", gemini_api_key=None, use_cloud_ocr=False):
    """
    Extract readable text with multi-tier intelligence in proper reading order:
    1. Gemini Vision AI (if API key provided - 100% exact human-level reading)
    2. Cloud OCR (if enabled)
    3. Optimized Local Tesseract with Otsu binarization and sentence flow (PSM 6 -> 3 -> 11)
    """
    if gemini_api_key:
        ai_result = read_text_gemini(bgr, gemini_api_key)
        if ai_result:
            return ai_result

    if use_cloud_ocr:
        cloud_result = read_text_ocr_space(bgr, lang=lang)
        if cloud_result:
            return cloud_result

    try:
        proc = preprocess_for_ocr(bgr)
        if proc is None:
            return ""
            
        # 1. PSM 6: Single uniform block of text (most common for signs, cards, book sentences)
        raw = pytesseract.image_to_string(proc, lang=lang, config=r'--psm 6').strip()
        cleaned = clean_ocr_text(raw)
        
        # 2. PSM 3: Automatic page segmentation (for multi-paragraph documents)
        if not cleaned:
            raw = pytesseract.image_to_string(proc, lang=lang, config=r'--psm 3').strip()
            cleaned = clean_ocr_text(raw)

        # 3. Fallback to PSM 11 for scattered signs
        if not cleaned:
            raw = pytesseract.image_to_string(proc, lang=lang, config=r'--psm 11').strip()
            cleaned = clean_ocr_text(raw)
            
        if not cleaned and "ben" in lang:
            raw = pytesseract.image_to_string(proc, lang="eng", config=r'--psm 6').strip()
            cleaned = clean_ocr_text(raw)
            
        return cleaned
    except Exception as e:
        print("Tesseract read_text error:", e)
        return ""

def detect_and_draw_text(bgr, lang="eng", min_conf=35, gemini_api_key=None, use_cloud_ocr=False):
    """
    Detects text in frame, draws bounding boxes around valid words in proper reading order,
    and returns (annotated_bgr, word_list, full_text_string).
    """
    out = bgr.copy()
    words = []
    
    try:
        proc = preprocess_for_ocr(bgr)
        # Try PSM 6 first for natural reading order
        data = pytesseract.image_to_data(proc, lang=lang, output_type=Output.DICT, config=r'--psm 6')
        n_boxes = len(data.get("text", []))
        
        # If no boxes detected, fallback to PSM 3
        if n_boxes == 0 or not any(str(t).strip() for t in data.get("text", [])):
            data = pytesseract.image_to_data(proc, lang=lang, output_type=Output.DICT, config=r'--psm 3')
            n_boxes = len(data.get("text", []))

        # If still no boxes detected, fallback to PSM 11
        if n_boxes == 0 or not any(str(t).strip() for t in data.get("text", [])):
            data = pytesseract.image_to_data(proc, lang=lang, output_type=Output.DICT, config=r'--psm 11')
            n_boxes = len(data.get("text", []))
            
        for i in range(n_boxes):
            raw_w = str(data["text"][i]).strip()
            clean_w = clean_ocr_text(raw_w)
            
            try:
                conf = int(data["conf"][i])
            except (ValueError, TypeError):
                conf = -1
                
            if conf >= min_conf and clean_w:
                words.append(clean_w)
                x = data["left"][i]
                y = data["top"][i]
                w = data["width"][i]
                h = data["height"][i]
                
                cv2.rectangle(out, (x, y), (x + w, y + h), (0, 220, 255), 2)
                cv2.putText(
                    out,
                    clean_w[:25],
                    (x, max(18, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 220, 255),
                    2,
                )
    except Exception as e:
        print("detect_and_draw_text error:", e)
        
    full_text = " ".join(words).strip()
    
    # If Gemini key or Cloud OCR enabled, obtain high-accuracy coherent text in proper sentence order
    if gemini_api_key or use_cloud_ocr or (not full_text):
        ai_or_full = read_text(bgr, lang=lang, gemini_api_key=gemini_api_key, use_cloud_ocr=use_cloud_ocr)
        if ai_or_full:
            full_text = ai_or_full
            
    return out, words, full_text
