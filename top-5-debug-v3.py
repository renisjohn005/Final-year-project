import numpy as np
import random
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd


DEBUG = True
def dprint(*args):
    if DEBUG:
        print(*args, flush=True)
crop_model = joblib.load("crop_recommendation_model.pkl")
crop_encoder = joblib.load("crop_label_encoder.pkl")
CROPS_LIST_NEW = ["Rice", "Pigeon Pea", "Cotton", "Maize", "Green Gram", "Black Gram", "Chickpea"]
CROP_FAMILIES = {
    "Rice": "Poaceae_Cereal", "Maize": "Poaceae_Cereal",
    "Pigeon Pea": "Fabaceae_Legume", "Green Gram": "Fabaceae_Legume",
    "Black Gram": "Fabaceae_Legume", "Chickpea": "Fabaceae_Legume",
    "Banana": "Musaceae_Fruit", "Cotton": "Malvaceae_Fiber"
}
CROP_BASE_YIELD = {
    "Rice": 3.5, "Pigeon Pea": 2.8, "Banana": 5.0,
    "Cotton": 2.5, "Maize": 2.0, "Green Gram": 2.2,
    "Black Gram": 2.3, "Chickpea": 2.7
}
crops_list = CROPS_LIST_NEW


def recommend_model(npk, climate):
    N = npk[0]
    if N > 110: return "Rice"
    if N < 80: return "Green Gram"
    if climate['temp'] > 30: return "Cotton"
    return "Maize"

def recommend_model_all(npk, climate):
    feature_names = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    X_input = pd.DataFrame([[npk[0], npk[1], npk[2], climate['temp'], climate['humidity'], 6.5, climate['rainfall']]],
                           columns=feature_names)
    probabilities = crop_model.predict_proba(X_input)[0]

    model_crops = [c.lower().replace(" ", "") for c in crop_encoder.inverse_transform(crop_model.classes_)]
    prob_dict = dict(zip(model_crops, probabilities))
    dprint("Probabilities:", prob_dict)
    return prob_dict
def recommend_model_all_sequence(npk_sequence, climate):
    feature_names = ['N','P','K','temperature','humidity','ph','rainfall']
    X_input = pd.DataFrame([
        [npk[0], npk[1], npk[2], climate['temp'], climate['humidity'], 6.5, climate['rainfall']]
        for npk in npk_sequence
    ], columns=feature_names)
    probs = crop_model.predict_proba(X_input)  
    model_crops = [c.lower().replace(" ", "") for c in crop_encoder.inverse_transform(crop_model.classes_)]
    prob_dicts = [dict(zip(model_crops, p)) for p in probs]
    return prob_dicts

def crop_recommendation_score(sequence, initial_npk, climate):
    npk = initial_npk.copy()
    score = 0.0
    npk_sequence = []
    for crop in sequence:
        npk_sequence.append(npk.copy())
        npk = update_npk(npk, crop)

    prob_dicts = recommend_model_all_sequence(npk_sequence, climate)
    for crop, prob_dict in zip(sequence, prob_dicts):
        crop_key = crop.lower().replace(" ", "")
        score += prob_dict.get(crop_key, 0.0)

    return score / len(sequence)


def crop_recommendation_score0(sequence, initial_npk, climate):
    npk = initial_npk.copy()
    score = 0.0
    for crop in sequence:
        crop_key = crop.lower().replace(" ", "")
        prob_dict = recommend_model_all(npk, climate)
        score += prob_dict.get(crop_key, 0.0)
        npk = update_npk(npk, crop)
    dprint("Recommendation score:", score / len(sequence))
    return score / len(sequence)

def yield_model(crop, npk, climate):
    base_yield = CROP_BASE_YIELD.get(crop, 3.0)
    adjustment = (npk[0] - 100) * 0.005 + (npk[1] - 50) * 0.005 + (npk[2] - 30) * 0.005
    noise = np.random.uniform(-0.2, 0.2)
    y = max(0.0, base_yield + adjustment + noise)
    dprint(f"Yield for {crop} with NPK={npk}: {y}")
    return y

def update_npk(npk, crop):
    N, P, K = npk
    if crop in ["Rice", "Maize"]: N, P, K = N-15, P-5, K-10
    elif crop in ["Pigeon Pea", "Green Gram", "Black Gram", "Chickpea"]: N, P, K = N+10, P-2, K-5
    elif crop == "Banana": N, P, K = N-10, P-4, K-20
    elif crop == "Cotton": N, P, K = N-12, P-4, K-8
    new_npk = [max(N,0), max(P,0), max(K,0)]
    dprint(f"NPK after {crop}: {new_npk}")
    return new_npk

def fitness(sequence, initial_npk, climate, rotationLength):
    dprint("Evaluating fitness for sequence:", sequence)
    npk = initial_npk.copy()
    total_yield = 0.0
    structural_penalty = 0.0

    for i, crop in enumerate(sequence):
        if i > 0:
            if crop == sequence[i-1]: structural_penalty += 5.0
            if CROP_FAMILIES.get(crop) == CROP_FAMILIES.get(sequence[i-1]): structural_penalty += 3.0
        total_yield += yield_model(crop, npk, climate)
        npk = update_npk(npk, crop)

    avg_yield = total_yield / rotationLength
    nutrient_health = sum(npk) / 300
    normalized_yield_score = avg_yield * nutrient_health
    recommend_score = crop_recommendation_score(sequence, initial_npk, climate)
    normalized_penalty = structural_penalty / rotationLength
    fitness_value = (0.75*normalized_yield_score + 0.25*recommend_score) - normalized_penalty
    dprint(f"Fitness: {fitness_value}, Final NPK: {npk}")
    return fitness_value, npk
def get_allowed_crops(last_crop):
    if last_crop is None: return crops_list
    last_family = CROP_FAMILIES.get(last_crop)
    options = [c for c in crops_list if c != last_crop]
    if last_family:
        allowed = [c for c in options if CROP_FAMILIES.get(c) != last_family]
        if allowed: return allowed
    return options

def get_non_repeating_crop(last_crop):
    allowed = get_allowed_crops(last_crop)
    return random.choice(allowed)

def crossover(parent1, parent2, ROTATION_LENGTH):
    point = random.randint(1, ROTATION_LENGTH-1)
    child1 = parent1[:point] + parent2[point:]
    child2 = parent2[:point] + parent1[point:]
    if CROP_FAMILIES.get(child1[point]) == CROP_FAMILIES.get(child1[point-1]) or child1[point] == child1[point-1]:
        child1[point] = get_non_repeating_crop(child1[point-1])
    if CROP_FAMILIES.get(child2[point]) == CROP_FAMILIES.get(child2[point-1]) or child2[point] == child2[point-1]:
        child2[point] = get_non_repeating_crop(child2[point-1])
    return child1, child2

def mutate(sequence, ROTATION_LENGTH, MUTATION_RATE):
    mutated_sequence = sequence[:]
    if random.random() < MUTATION_RATE:
        idx = random.randint(0, ROTATION_LENGTH-1)
        last_crop = mutated_sequence[idx-1] if idx>0 else None
        mutated_sequence[idx] = get_non_repeating_crop(last_crop)
    return mutated_sequence

def create_valid_unique_sequence(unique_sequences_set, ROTATION_LENGTH):
    while True:
        sequence = []
        last_crop = None
        for i in range(ROTATION_LENGTH):
            new_crop = get_non_repeating_crop(last_crop)
            sequence.append(new_crop)
            last_crop = new_crop
        seq_tuple = tuple(sequence)
        if seq_tuple not in unique_sequences_set:
            return sequence, seq_tuple

app = Flask(__name__)
CORS(app)

@app.route('/optimize_rotation', methods=['POST'])
def optimize_rotation():
    dprint("Request received")
    data = request.json
    dprint("Input data:", data)

    initial_npk = [data['initialN'], data['initialP'], data['initialK']]
    climate = {'temp': data['temp'], 'rainfall': data['rainfall'], 'humidity': data['humidity']}
    POP_SIZE = 20
    NUM_GENERATIONS = 1
    MUTATION_RATE = 0.4
    ROTATION_LENGTH = data['rotationLength']

    population, unique_sequences = [], set()
    while len(population) < POP_SIZE:
        seq, seq_tuple = create_valid_unique_sequence(unique_sequences, ROTATION_LENGTH)
        population.append(seq)
        unique_sequences.add(seq_tuple)
    dprint("Initial population created")

    global_best_fit = -float('inf')
    for gen in range(NUM_GENERATIONS):
        dprint(f"Generation {gen+1}/{NUM_GENERATIONS}")
        scores = [(seq, fitness(seq, initial_npk, climate, ROTATION_LENGTH)) for seq in population]
        scores.sort(key=lambda x: x[1][0], reverse=True)
        current_best_fit = scores[0][1][0]
        if current_best_fit > global_best_fit: global_best_fit = current_best_fit
        dprint("Best fitness this gen:", current_best_fit)

        selected = [seq for seq,_ in scores[:POP_SIZE//2]]
        next_gen_list, unique_sequences_for_gen = [], set()
        for seq in selected:
            next_gen_list.append(seq)
            unique_sequences_for_gen.add(tuple(seq))

        candidates = []
        while len(candidates) < POP_SIZE*2:
            p1, p2 = random.sample(selected,2)
            c1, c2 = crossover(p1,p2,ROTATION_LENGTH)
            candidates.append(mutate(c1,ROTATION_LENGTH,MUTATION_RATE))
            candidates.append(mutate(c2,ROTATION_LENGTH,MUTATION_RATE))

        for seq in candidates:
            if len(next_gen_list)>=POP_SIZE: break
            seq_tuple = tuple(seq)
            if seq_tuple not in unique_sequences_for_gen:
                is_valid=True
                for i in range(1,ROTATION_LENGTH):
                    if seq[i]==seq[i-1] or CROP_FAMILIES.get(seq[i])==CROP_FAMILIES.get(seq[i-1]):
                        is_valid=False; break
                if is_valid:
                    next_gen_list.append(seq)
                    unique_sequences_for_gen.add(seq_tuple)
        while len(next_gen_list)<POP_SIZE:
            seq, seq_tuple = create_valid_unique_sequence(unique_sequences_for_gen, ROTATION_LENGTH)
            next_gen_list.append(seq)
            unique_sequences_for_gen.add(seq_tuple)
        population = next_gen_list

    # Prepare results
    unique_top_results = {}
    for seq in population:
        seq_tuple = tuple(seq)
        if seq_tuple not in unique_top_results:
            fit, final_npk = fitness(seq, initial_npk, climate, ROTATION_LENGTH)
            unique_top_results[seq_tuple] = (fit, final_npk)

    ranked_results = [{"seq": list(seq_tuple), "fit": fit, "final_npk": npk} 
                      for seq_tuple,(fit,npk) in unique_top_results.items()]
    ranked_results.sort(key=lambda x: x['fit'], reverse=True)

    dprint("Optimization finished, top fitness:", ranked_results[0]['fit'])
    return jsonify({"top_5": ranked_results[:5], "initial_npk": initial_npk})

if __name__ == '__main__':
    app.run(debug=False, use_reloader=False, port=5000)
