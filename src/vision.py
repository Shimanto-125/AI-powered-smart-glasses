import cv2

# Bengali class name translations for natural voice announcements
BN_NAMES = {
    "person": "মানুষ",
    "bicycle": "বাইসাইকেল",
    "car": "গাড়ি",
    "motorcycle": "মোটরসাইকেল",
    "airplane": "উড়োজাহাজ",
    "bus": "বাস",
    "train": "ট্রেন",
    "truck": "ট্রাক",
    "boat": "নৌকা",
    "traffic light": "ট্রাফিক লাইট",
    "fire hydrant": "ফায়ার হাইড্র্যান্ট",
    "stop sign": "স্টপ সাইন",
    "parking meter": "পার্কিং মিটার",
    "bench": "বেঞ্চ",
    "bird": "পাখি",
    "cat": "বিড়াল",
    "dog": "কুকুর",
    "horse": "ঘোড়া",
    "sheep": "ভেড়া",
    "cow": "গরু",
    "elephant": "হাতি",
    "bear": "ভালুক",
    "zebra": "জেব্রা",
    "giraffe": "জিরাফ",
    "backpack": "ব্যাগ",
    "umbrella": "ছাতা",
    "handbag": "হ্যান্ডব্যাগ",
    "tie": "টাই",
    "suitcase": "স্যুটকেস",
    "frisbee": "ফ্রিসবি",
    "skis": "স্কি",
    "snowboard": "স্নোবোর্ড",
    "sports ball": "বল",
    "kite": "ঘুড়ি",
    "baseball bat": "ব্যাট",
    "baseball glove": "গ্লাভস",
    "skateboard": "স্কেটবোর্ড",
    "surfboard": "সার্ফবোর্ড",
    "tennis racket": "র‌্যাকেট",
    "bottle": "বোতল",
    "wine glass": "গ্লাস",
    "cup": "কাপ",
    "fork": "কাঁটাচামচ",
    "knife": "ছুরি",
    "spoon": "চামচ",
    "bowl": "বাটি",
    "banana": "কলা",
    "apple": "আপেল",
    "sandwich": "স্যান্ডউইচ",
    "orange": "কমলা",
    "broccoli": "ব্রকলি",
    "carrot": "গাজর",
    "hot dog": "হট ডগ",
    "pizza": "পিজ্জা",
    "donut": "ডোনাট",
    "cake": "কেক",
    "chair": "চেয়ার",
    "couch": "সোফা",
    "potted plant": "গাছের টব",
    "bed": "বিছানা",
    "dining table": "ডাইনিং টেবিল",
    "toilet": "টয়লেট",
    "tv": "টিভি",
    "laptop": "ল্যাপটপ",
    "mouse": "মাউস",
    "remote": "রিমোট",
    "keyboard": "কিবোর্ড",
    "cell phone": "মোবাইল ফোন",
    "microwave": "মাইক্রোওয়েভ",
    "oven": "ওভেন",
    "toaster": "টোস্টার",
    "sink": "সিঙ্ক",
    "refrigerator": "ফ্রিজ",
    "book": "বই",
    "clock": "ঘড়ি",
    "vase": "ফুলদানি",
    "scissors": "কাঁচি",
    "teddy bear": "টেডি বিয়ার",
    "hair drier": "হেয়ার ড্রায়ার",
    "toothbrush": "টুথব্রাশ",
}

# Real-world estimated average widths (meters) for all common COCO classes
REAL_WIDTHS_M = {
    # Persons & Transport
    "person": 0.50, "bicycle": 0.60, "car": 1.80, "motorcycle": 0.80, "airplane": 15.0,
    "bus": 2.50, "train": 3.00, "truck": 2.50, "boat": 2.20,
    # Traffic & Outdoors
    "traffic light": 0.35, "fire hydrant": 0.40, "stop sign": 0.60, "parking meter": 0.30, "bench": 1.40,
    # Animals
    "bird": 0.15, "cat": 0.25, "dog": 0.35, "horse": 1.80, "sheep": 0.60, "cow": 1.80,
    "elephant": 3.00, "bear": 1.50, "zebra": 1.60, "giraffe": 2.00,
    # Accessories & Personal items
    "backpack": 0.35, "umbrella": 0.85, "handbag": 0.30, "tie": 0.10, "suitcase": 0.50,
    # Sports
    "frisbee": 0.25, "skis": 0.20, "snowboard": 0.30, "sports ball": 0.22, "kite": 0.60,
    "baseball bat": 0.10, "baseball glove": 0.25, "skateboard": 0.20, "surfboard": 0.50, "tennis racket": 0.30,
    # Kitchenware & Dining
    "bottle": 0.08, "wine glass": 0.08, "cup": 0.09, "fork": 0.04, "knife": 0.04, "spoon": 0.04, "bowl": 0.16,
    # Food
    "banana": 0.15, "apple": 0.08, "sandwich": 0.12, "orange": 0.08, "broccoli": 0.15, "carrot": 0.04,
    "hot dog": 0.15, "pizza": 0.30, "donut": 0.10, "cake": 0.25,
    # Indoor & Furniture
    "chair": 0.55, "couch": 1.80, "potted plant": 0.30, "bed": 1.50, "dining table": 1.20, "toilet": 0.50,
    "tv": 0.90, "laptop": 0.35, "mouse": 0.08, "remote": 0.06, "keyboard": 0.45, "cell phone": 0.08,
    "microwave": 0.50, "oven": 0.60, "toaster": 0.25, "sink": 0.50, "refrigerator": 0.75, "book": 0.20,
    "clock": 0.25, "vase": 0.18, "scissors": 0.10, "teddy bear": 0.30, "hair drier": 0.20, "toothbrush": 0.03
}

def to_bn_number(num_float):
    """Convert float to Bengali digit string, e.g. 1.2 -> '১.২'."""
    bn_map = {'0': '০', '1': '১', '2': '২', '3': '৩', '4': '৪', '5': '৫', '6': '৬', '7': '৭', '8': '৮', '9': '৯', '.': '.'}
    return "".join(bn_map.get(c, c) for c in f"{num_float:.1f}")

def direction(x1, x2, width):
    c = (x1 + x2) / 2
    return "বাম পাশে" if c < width * 0.35 else ("ডান পাশে" if c > width * 0.65 else "সামনে")

def distance_m(box_width_px, real_width_m, focal_px=None, frame_width=640):
    """
    Calculate approximate distance in meters using pinhole camera model.
    If focal length is not calibrated or 0, uses realistic default ~ frame_width * 1.05.
    Always returns a clean, bounded distance estimate in meters.
    """
    if box_width_px <= 0:
        return None
    focal = float(focal_px) if focal_px and float(focal_px) > 0 else (float(frame_width) * 1.05)
    real_w = float(real_width_m) if real_width_m and float(real_width_m) > 0 else 0.35
    dist = (focal * real_w) / float(box_width_px)
    if dist < 0.2:
        return 0.2
    if dist > 35.0:
        return 35.0
    return round(dist, 1)

def light_color(crop):
    # Experimental HSV heuristic only; NOT reliable traffic-signal recognition.
    if crop is None or crop.size == 0:
        return "অজানা"
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    m = (s > 90) & (v > 100)
    counts = {
        "লাল": int((((h < 10) | (h > 170)) & m).sum()),
        "হলুদ": int((((h >= 15) & (h <= 35)) & m).sum()),
        "সবুজ": int((((h >= 36) & (h <= 90)) & m).sum()),
    }
    k = max(counts, key=counts.get)
    return k if counts[k] >= 8 else "অজানা"

def analyze(frame, model, conf=0.35, focal_px=None):
    H, W = frame.shape[:2]
    out = frame.copy()
    found = []
    msgs = []
    
    for r in model.predict(frame, conf=conf, verbose=False):
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cls = int(box.cls[0])
            score = float(box.conf[0])
            name = model.names.get(cls, str(cls))
            bn_name = BN_NAMES.get(name.lower(), name)
            dir_str = direction(x1, x2, W)
            
            box_w = max(1, x2 - x1)
            real_w = REAL_WIDTHS_M.get(name.lower(), 0.35)
            d = distance_m(box_w, real_w, focal_px, frame_width=W)
            
            msg = f"{bn_name} {dir_str}"
            label_text = f"{name} {score:.2f}"
            if d is not None:
                msg += f", আনুমানিক {to_bn_number(d)} মিটার"
                label_text += f" ({d:.1f}m)"
                
            if name == "traffic light":
                state = light_color(frame[max(0, y1):min(H, y2), max(0, x1):min(W, x2)])
                msg += f", রং {state}"
                
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 220, 0), 2)
            cv2.putText(
                out,
                label_text,
                (x1, max(20, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 220, 0),
                2,
            )
            found.append({
                "object": name,
                "bangla": bn_name,
                "confidence": round(score, 3),
                "distance_m": d,
                "message": msg
            })
            msgs.append(msg)
            
    return out, found, list(dict.fromkeys(msgs))
