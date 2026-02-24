import random
import numpy as np
import joblib 

RECOMMENDATION_MODEL_PATH = 'crop_recommender_model.joblib'
YIELD_MODEL_PATH = 'yield_predictor_model.joblib'

loaded_recommender = None
loaded_predictor = None

try:
    loaded_recommender = joblib.load(RECOMMENDATION_MODEL_PATH)
    loaded_predictor = joblib.load(YIELD_MODEL_PATH)
except FileNotFoundError:
    pass
except Exception:
    pass

CROPS_LIST_NEW = ["Rice", "Pigeon Pea", "Cotton", "Maize", "Green Gram", "Black Gram", "Chickpea"]

CROP_FAMILIES = {
    "Rice": "Poaceae_Cereal",
    "Maize": "Poaceae_Cereal",
    "Pigeon Pea": "Fabaceae_Legume",
    "Green Gram": "Fabaceae_Legume",
    "Black Gram": "Fabaceae_Legume",
    "Chickpea": "Fabaceae_Legume",
    "Banana": "Musaceae_Fruit",
    "Cotton": "Malvaceae_Fiber"
}

CROP_BASE_YIELD = {
    "Rice": 3.5, "Pigeon Pea": 2.8, "Banana": 5.0, 
    "Cotton": 2.5, "Maize": 2.0, "Green Gram": 2.2, 
    "Black Gram": 2.3, "Chickpea": 2.7
}

def recommend_model(npk, climate):
    if loaded_recommender:
        try:
            features = np.array([
                npk[0], npk[1], npk[2], 
                climate['temp'], climate['rainfall'], climate['humidity']
            ]).reshape(1, -1)
            predicted_crop = loaded_recommender.predict(features)[0]
            if predicted_crop in CROPS_LIST_NEW:
                return predicted_crop
        except Exception:
            pass
    return random.choice(CROPS_LIST_NEW)

def yield_model(crop, npk, climate):
    if loaded_predictor:
        try:
            crop_to_int = {name: i for i, name in enumerate(CROPS_LIST_NEW)}
            crop_encoded = crop_to_int.get(crop, -1)
            if crop_encoded == -1: return 0.0
            features = np.array([
                crop_encoded, npk[0], npk[1], npk[2], 
                climate['temp'], climate['rainfall'], climate['humidity']
            ]).reshape(1, -1)
            predicted_yield = loaded_predictor.predict(features)[0]
            return max(0.0, predicted_yield)
        except Exception:
            pass
    noise = np.random.uniform(-0.2, 0.2)
    return CROP_BASE_YIELD.get(crop, 3.0) + noise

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

POP_SIZE = 20
NUM_GENERATIONS = 100
ROTATION_LENGTH = 4
MUTATION_RATE = 0.4

crops_list = CROPS_LIST_NEW
initial_npk = [120, 80, 60]
climate = {"temp": 30, "rainfall": 200, "humidity": 70}

def fitness(sequence):
    npk = initial_npk.copy()
    total_yield = 0
    for i, crop in enumerate(sequence):
        if i > 0:
            if crop == sequence[i-1]:
                total_yield -= 5.0
            prev_family = CROP_FAMILIES.get(sequence[i-1])
            current_family = CROP_FAMILIES.get(crop)
            if prev_family and current_family and prev_family == current_family:
                total_yield -= 3.0
        recommended_crop = recommend_model(npk, climate)
        if crop != recommended_crop:
            total_yield -= 0.5
        y = yield_model(crop, npk, climate)
        total_yield += y
        npk = update_npk(npk, crop)
    nutrient_health = sum(npk) / 300
    return total_yield * nutrient_health

def get_allowed_crops(last_crop):
    if last_crop is None:
        return crops_list
    last_family = CROP_FAMILIES.get(last_crop)
    options = [c for c in crops_list if c != last_crop]
    if last_family:
        allowed_options = [c for c in options if CROP_FAMILIES.get(c) != last_family]
        if allowed_options:
            return allowed_options
    return options

def get_non_repeating_crop(last_crop):
    allowed = get_allowed_crops(last_crop)
    return random.choice(allowed)

def crossover(parent1, parent2):
    point = random.randint(1, ROTATION_LENGTH - 1)
    child1 = parent1[:point] + parent2[point:]
    child2 = parent2[:point] + parent1[point:]
    prev_crop = child1[point - 1]
    if CROP_FAMILIES.get(child1[point]) == CROP_FAMILIES.get(prev_crop):
        child1[point] = get_non_repeating_crop(prev_crop)
    prev_crop = child2[point - 1]
    if CROP_FAMILIES.get(child2[point]) == CROP_FAMILIES.get(prev_crop):
        child2[point] = get_non_repeating_crop(prev_crop)
    return child1, child2

def mutate(sequence):
    mutated_sequence = sequence[:]
    if random.random() < MUTATION_RATE:
        idx = random.randint(0, ROTATION_LENGTH - 1)
        last_crop = mutated_sequence[idx - 1] if idx > 0 else None
        mutated_sequence[idx] = get_non_repeating_crop(last_crop)
    return mutated_sequence

def create_valid_unique_sequence(unique_sequences_set):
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

if __name__ == "__main__":
    print("\nStarting Genetic Algorithm for Crop Rotation Optimization...")
    print(f"Crop List: {crops_list}")
    print(f"Configuration: Rotation Length={ROTATION_LENGTH}, Generations={NUM_GENERATIONS}, Pop Size={POP_SIZE}, Mutation Rate={MUTATION_RATE}")
    print("Constraints: No sequential family repetition. ALL sequences in population are unique.")
    print("-" * 50)

    population = []
    unique_sequences = set()
    while len(population) < POP_SIZE:
        new_sequence, seq_tuple = create_valid_unique_sequence(unique_sequences)
        population.append(new_sequence)
        unique_sequences.add(seq_tuple)

    global_best_seq = None
    global_best_fit = -float('inf')

    for generation in range(NUM_GENERATIONS):
        scores = [(seq, fitness(seq)) for seq in population]
        scores.sort(key=lambda x: x[1], reverse=True)

        current_best_seq, current_best_fit = scores[0]
        if current_best_fit > global_best_fit:
            global_best_fit = current_best_fit
            global_best_seq = current_best_seq

        print(f"Gen {generation+1:02d}: Best Sequence = {current_best_seq}, Fitness = {current_best_fit:.4f}")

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
            c1, c2 = crossover(p1, p2)
            candidates.append(mutate(c1))
            candidates.append(mutate(c2))

        for sequence in candidates:
            if len(next_gen_list) >= POP_SIZE:
                break
            seq_tuple = tuple(sequence)
            if seq_tuple not in unique_sequences_for_gen:
                is_valid_local = True
                for i in range(1, ROTATION_LENGTH):
                    prev_family = CROP_FAMILIES.get(sequence[i-1])
                    current_family = CROP_FAMILIES.get(sequence[i])
                    if sequence[i] == sequence[i-1] or prev_family == current_family:
                        is_valid_local = False
                        break
                if is_valid_local:
                    next_gen_list.append(sequence)
                    unique_sequences_for_gen.add(seq_tuple)

        while len(next_gen_list) < POP_SIZE:
            new_sequence, seq_tuple = create_valid_unique_sequence(unique_sequences_for_gen)
            next_gen_list.append(new_sequence)
            unique_sequences_for_gen.add(seq_tuple)

        population = next_gen_list

    final_scores = [(seq, fitness(seq)) for seq in population]
    unique_top_results = {}

    for seq, fit in final_scores:
        seq_tuple = tuple(seq)
        if seq_tuple not in unique_top_results:
            final_npk = initial_npk.copy()
            for crop in seq:
                final_npk = update_npk(final_npk, crop)
            unique_top_results[seq_tuple] = (fit, final_npk)

    ranked_results = [(list(seq_tuple), fit, npk) for seq_tuple, (fit, npk) in unique_top_results.items()]
    ranked_results.sort(key=lambda x: x[1], reverse=True)

    top_5 = ranked_results[:5]

    print("-" * 50)
    print("\nTop 5 Best Crop Rotation Sequences Found:")
    print("--------------------------------------------------")
    for rank, (seq, fit, final_npk) in enumerate(top_5):
        print(f"| Rank {rank+1: <2} | Seq: {seq} | Fitness: {fit:.4f} | Final NPK: {final_npk}")
    print("--------------------------------------------------")
