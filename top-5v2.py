import numpy as np
import random
from flask import Flask, request, jsonify
from flask_cors import CORS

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

def yield_model(crop, npk, climate):
    base_yield = CROP_BASE_YIELD.get(crop, 3.0)
    adjustment = 0
    adjustment += (npk[0] - 100) * 0.005
    adjustment += (npk[1] - 50) * 0.005
    adjustment += (npk[2] - 30) * 0.005
    noise = np.random.uniform(-0.2, 0.2)
    return max(0.0, base_yield + adjustment + noise)

def update_npk(npk, crop):
    N, P, K = npk
    if crop in ["Rice", "Maize"]:
        N -= 15; P -= 5; K -= 10
    elif crop in ["Pigeon Pea", "Green Gram", "Black Gram", "Chickpea"]:
        N += 10; P -= 2; K -= 5
    elif crop == "Banana":
        N -= 10; P -= 4; K -= 20
    elif crop == "Cotton":
        N -= 12; P -= 4; K -= 8
    return [max(N, 0), max(P, 0), max(K, 0)]

def fitness(sequence, initial_npk, climate, rotationLength):
    npk = initial_npk.copy()
    total_yield = 0
    for i, crop in enumerate(sequence):
        if i > 0:
            if crop == sequence[i-1]: total_yield -= 5.0
            prev_family = CROP_FAMILIES.get(sequence[i-1])
            current_family = CROP_FAMILIES.get(crop)
            if prev_family and current_family and prev_family == current_family:
                total_yield -= 3.0
        recommended_crop = recommend_model(npk, climate)
        if crop != recommended_crop: total_yield -= 0.5
        y = yield_model(crop, npk, climate)
        total_yield += y
        npk = update_npk(npk, crop)
    nutrient_health = sum(npk) / 300
    return total_yield * nutrient_health, npk

def get_allowed_crops(last_crop):
    if last_crop is None: return crops_list
    last_family = CROP_FAMILIES.get(last_crop)
    options = [c for c in crops_list if c != last_crop]
    if last_family:
        allowed_options = [c for c in options if CROP_FAMILIES.get(c) != last_family]
        if allowed_options: return allowed_options
    return options

def get_non_repeating_crop(last_crop):
    allowed = get_allowed_crops(last_crop)
    return random.choice(allowed)

def crossover(parent1, parent2, ROTATION_LENGTH):
    point = random.randint(1, ROTATION_LENGTH - 1)
    child1 = parent1[:point] + parent2[point:]
    child2 = parent2[:point] + parent1[point:]
    prev_crop = child1[point - 1]
    if CROP_FAMILIES.get(child1[point]) == CROP_FAMILIES.get(prev_crop) or child1[point] == prev_crop:
        child1[point] = get_non_repeating_crop(prev_crop)
    prev_crop = child2[point - 1]
    if CROP_FAMILIES.get(child2[point]) == CROP_FAMILIES.get(prev_crop) or child2[point] == prev_crop:
        child2[point] = get_non_repeating_crop(prev_crop)
    return child1, child2

def mutate(sequence, ROTATION_LENGTH, MUTATION_RATE):
    mutated_sequence = sequence[:]
    if random.random() < MUTATION_RATE:
        idx = random.randint(0, ROTATION_LENGTH - 1)
        last_crop = mutated_sequence[idx - 1] if idx > 0 else None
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
    data = request.json
    initial_npk = [data['initialN'], data['initialP'], data['initialK']]
    climate = {'temp': data['temp'], 'rainfall': data['rainfall'], 'humidity': data['humidity']}
    POP_SIZE = 20
    NUM_GENERATIONS = 100
    MUTATION_RATE = 0.4
    ROTATION_LENGTH = data['rotationLength']
    
    population = []
    unique_sequences = set()
    while len(population) < POP_SIZE:
        new_sequence, seq_tuple = create_valid_unique_sequence(unique_sequences, ROTATION_LENGTH)
        population.append(new_sequence)
        unique_sequences.add(seq_tuple)

    global_best_fit = -float('inf')

    for generation in range(NUM_GENERATIONS):
        scores = [(seq, fitness(seq, initial_npk, climate, ROTATION_LENGTH)) for seq in population]
        scores.sort(key=lambda x: x[1][0], reverse=True)
        current_best_fit = scores[0][1][0]
        if current_best_fit > global_best_fit: global_best_fit = current_best_fit
        selected = [seq for seq, _ in scores[:POP_SIZE // 2]]

        next_gen_list = []
        unique_sequences_for_gen = set()
        for seq in selected:
            seq_tuple = tuple(seq)
            next_gen_list.append(seq)
            unique_sequences_for_gen.add(seq_tuple)

        candidates = []
        while len(candidates) < POP_SIZE * 2:
            p1, p2 = random.sample(selected, 2)
            c1, c2 = crossover(p1, p2, ROTATION_LENGTH)
            candidates.append(mutate(c1, ROTATION_LENGTH, MUTATION_RATE))
            candidates.append(mutate(c2, ROTATION_LENGTH, MUTATION_RATE))

        for sequence in candidates:
            if len(next_gen_list) >= POP_SIZE: break
            seq_tuple = tuple(sequence)
            if seq_tuple not in unique_sequences_for_gen:
                is_valid_local = True
                for i in range(1, ROTATION_LENGTH):
                    prev_family = CROP_FAMILIES.get(sequence[i-1])
                    current_family = CROP_FAMILIES.get(sequence[i])
                    if sequence[i] == sequence[i-1] or prev_family == current_family:
                        is_valid_local = False; break
                if is_valid_local:
                    next_gen_list.append(sequence)
                    unique_sequences_for_gen.add(seq_tuple)

        while len(next_gen_list) < POP_SIZE:
            new_sequence, seq_tuple = create_valid_unique_sequence(unique_sequences_for_gen, ROTATION_LENGTH)
            next_gen_list.append(new_sequence)
            unique_sequences_for_gen.add(seq_tuple)

        population = next_gen_list

    final_results = []
    unique_top_results = {}
    for seq in population:
        seq_tuple = tuple(seq)
        if seq_tuple not in unique_top_results:
            fit, final_npk = fitness(seq, initial_npk, climate, ROTATION_LENGTH)
            unique_top_results[seq_tuple] = (fit, final_npk)

    ranked_results = [
        {"seq": list(seq_tuple), "fit": fit, "final_npk": npk}
        for seq_tuple, (fit, npk) in unique_top_results.items()
    ]
    ranked_results.sort(key=lambda x: x['fit'], reverse=True)

    return jsonify({"top_5": ranked_results[:5], "initial_npk": initial_npk})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
