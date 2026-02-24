import numpy as np
import random
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
from collections import Counter

DEBUG = False
def dprint(*args):
    if DEBUG:
        print(*args, flush=True)

crop_model = joblib.load("crop_recommendation_model.pkl")
crop_encoder = joblib.load("crop_label_encoder.pkl")

CROPS_LIST_NEW = [
    "Rice", "Pigeon Pea", "Cotton",
    "Maize", "Green Gram", "Black Gram", "Chickpea"
]

LEGUMES = ["Pigeon Pea", "Green Gram", "Black Gram", "Chickpea"]

CROP_FAMILIES = {
    "Rice": "Poaceae", "Maize": "Poaceae",
    "Pigeon Pea": "Fabaceae", "Green Gram": "Fabaceae",
    "Black Gram": "Fabaceae", "Chickpea": "Fabaceae",
    "Cotton": "Malvaceae"
}

CROP_BASE_YIELD = {
    "Rice": 3.5, "Maize": 2.0, "Cotton": 2.5,
    "Pigeon Pea": 2.8, "Green Gram": 2.2,
    "Black Gram": 2.3, "Chickpea": 2.7
}

CROP_DURATION = {
    "Rice": 4, "Maize": 3, "Cotton": 5,
    "Pigeon Pea": 3, "Green Gram": 2,
    "Black Gram": 2, "Chickpea": 4
}

CROP_MONTHS = {
    "Rice": [6,7,8,9,10],
    "Maize": [5,6,7,8],
    "Cotton": [5,6,7,8,9],
    "Pigeon Pea": [6,7,8,9],
    "Green Gram": [3,4,5,6],
    "Black Gram": [5,6,7,8],
    "Chickpea": [10,11,12,1]
}


crops_list = CROPS_LIST_NEW
def sanitize_npk(npk, where="unknown"):
    if not isinstance(npk, (list, tuple)):
        raise TypeError(f"NPK corrupted at {where}: {npk}")
    if len(npk) != 3:
        raise ValueError(f"NPK length error at {where}: {npk}")
    return [int(npk[0]), int(npk[1]), int(npk[2])]

def soil_health_index(npk):
    N, P, K = sanitize_npk(npk, "soil_health")
    score = 100
    if N < 50: score -= 20
    if P < 25: score -= 15
    if K < 20: score -= 15
    return max(score, 0)

def climate_penalty(crop, climate, month=None):
  
    penalty = 0.0
    temp = climate.get('temp', 30)
    rainfall = climate.get('rainfall', 200)
    humidity = climate.get('humidity', 70)
    if crop == "Rice":
        if temp < 20: penalty += 1.0
        elif temp > 35: penalty += 0.5
    elif crop == "Cotton":
        if temp < 20: penalty += 0.8
        elif temp > 38: penalty += 0.5
    elif crop in ["Maize", "Pigeon Pea"]:
        if temp < 18: penalty += 0.7
        elif temp > 35: penalty += 0.4
    elif crop in LEGUMES: 
        if temp < 15: penalty += 0.6
        elif temp > 35: penalty += 0.3
    if crop == "Rice":
        if rainfall < 400: penalty += 1.0
        elif rainfall > 1200: penalty += 0.5
    elif crop == "Cotton":
        if rainfall < 600: penalty += 0.7
        elif rainfall > 1200: penalty += 0.4
    elif crop in ["Maize", "Pigeon Pea"]:
        if rainfall < 300: penalty += 0.5
        elif rainfall > 1000: penalty += 0.3
    elif crop in LEGUMES:
        if rainfall < 250: penalty += 0.4
        elif rainfall > 800: penalty += 0.2
    if crop in ["Rice", "Cotton"]:
        if humidity < 50: penalty += 0.3
        elif humidity > 90: penalty += 0.2
    elif crop in LEGUMES:
        if humidity < 40: penalty += 0.2
        elif humidity > 85: penalty += 0.1

    if month is not None:
        suitable_months = CROP_MONTHS.get(crop, [])
        if month not in suitable_months:
            penalty += 0.5 

    return penalty

def recommend_model_all_sequence(npk_sequence, climate):
    for i, n in enumerate(npk_sequence):
        npk_sequence[i] = sanitize_npk(n, "ML input")

    X = pd.DataFrame([
        [n, p, k, climate['temp'], climate['humidity'], 6.5, climate['rainfall']]
        for n, p, k in npk_sequence
    ], columns=['N','P','K','temperature','humidity','ph','rainfall'])

    probs = crop_model.predict_proba(X)
    crops = [
        c.lower().replace(" ", "")
        for c in crop_encoder.inverse_transform(crop_model.classes_)
    ]
    return [dict(zip(crops, p)) for p in probs]

def update_npk(npk, crop):
    N, P, K = sanitize_npk(npk, "update_npk")

    if crop in ["Rice", "Maize"]:
        N, P, K = N-15, P-5, K-10
    elif crop in LEGUMES:
        N, P, K = N+10, P-2, K-5
    elif crop == "Cotton":
        N, P, K = N-12, P-4, K-8

    return sanitize_npk([max(N,0), max(P,0), max(K,0)], "update_npk_out")

def yield_model(crop, npk, climate, prev_crop,month):
    npk = sanitize_npk(npk, "yield_model")
    base = CROP_BASE_YIELD.get(crop, 3.0)

    adj = (
        (npk[0] - 100) * 0.005 +
        (npk[1] - 50) * 0.005 +
        (npk[2] - 30) * 0.005
    )

    if prev_crop in LEGUMES:
        adj += 0.3
        
    if month not in CROP_MONTHS[crop]:
        adj -= 0.5
    adj -= climate_penalty(crop, climate,month)
    noise = np.random.uniform(-0.15, 0.15)
    return max(0, base + adj + noise)

def fitness(sequence, initial_npk, climate, rotation_len, priority, start_month=1):
    npk = sanitize_npk(initial_npk, "fitness_start")
    total_yield = 0
    penalty = 0
    explain = []
    npk_seq = []

    counts = Counter(sequence)
    month = start_month

    for i, crop in enumerate(sequence):
        prev = sequence[i-1] if i > 0 else None
        npk_seq.append(sanitize_npk(npk, f"fitness_step_{i}"))
        if prev:
            if crop == prev:
                penalty += 5
            if CROP_FAMILIES[crop] == CROP_FAMILIES[prev]:
                penalty += 3
        if counts[crop] > 2:
            penalty += 2 * counts[crop]
        if month not in CROP_MONTHS[crop]:
            penalty += 5 
        y = yield_model(crop, npk, climate, prev,month)
        total_yield += y
        explain.append({
            "crop": crop,
            "yield": round(y, 2),
            "npk_before": sanitize_npk(npk, "explain"),
            "month": month,
            "month_penalty": month not in CROP_MONTHS[crop]
        })

        npk = update_npk(npk, crop)
        month += CROP_DURATION[crop]
        while month > 12:
            month -= 12  
    probs = recommend_model_all_sequence(npk_seq, climate)
    rec_score = np.mean([
        p.get(c.lower().replace(" ", ""), 0)
        for c, p in zip(sequence, probs)
    ])

    soil = soil_health_index(npk)
    avg_yield = total_yield / rotation_len

    if priority == "profit":
        fit = 0.85 * avg_yield + 0.15 * rec_score
    elif priority == "soil":
        fit = 0.55 * avg_yield + 0.45 * (soil / 100)
    else:
        fit = 0.7 * avg_yield + 0.2 * rec_score + 0.1 * (soil / 100)

    fit -= penalty / rotation_len
    return fit, npk, soil, explain



def get_non_repeating_crop(last):
    options = [c for c in crops_list if c != last]
    if last:
        fam = CROP_FAMILIES[last]
        filtered = [c for c in options if CROP_FAMILIES[c] != fam]
        if filtered:
            options = filtered
    return random.choice(options)

def create_sequence(L):
    seq, last = [], None
    for _ in range(L):
        c = get_non_repeating_crop(last)
        seq.append(c)
        last = c
    return seq


app = Flask(__name__)
CORS(app)

@app.route("/optimize_rotation", methods=["POST"])
def optimize():
    data = request.json

    initial_npk = sanitize_npk([
        int(data['initialN']),
        int(data['initialP']),
        int(data['initialK'])
    ], "API input")

    climate = {
        "temp": float(data['temp']),
        "rainfall": float(data['rainfall']),
        "humidity": float(data['humidity'])
    }

    priority = data.get("priority", "balanced")
    L = int(data['rotationLength'])
    start_month = int(data.get("startMonth", 1))  

    POP, GEN = 20, 1
    population = [create_sequence(L) for _ in range(POP)]

    for _ in range(GEN):
        scored = [(s, fitness(s, initial_npk, climate, L, priority, start_month)) for s in population]
        scored.sort(key=lambda x: x[1][0], reverse=True)
        population = [s[0] for s in scored[:POP//2]]
        while len(population) < POP:
            population.append(create_sequence(L))

    results = []
    for seq in population:
        fit, npk, soil, exp = fitness(seq, initial_npk, climate, L, priority, start_month)
        results.append({
            "sequence": seq,
            "fitness": round(fit, 4),
            "final_npk": npk,
            "soil_health": soil,
            "explanation": exp
        })

    results.sort(key=lambda x: x['fitness'], reverse=True)
    return jsonify({"top_5": results[:5]})


if __name__ == "__main__":
    app.run(port=5000, debug=False)
