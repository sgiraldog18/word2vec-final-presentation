import numpy as np
import json

def most_similar_to_word(word, normalized, word2idx, idx2word, n=10):
    try:
        word_index = word2idx[word]
    except KeyError as e:
        print(f"Word not found in vocabulary: {e}")
        return ([],[])
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return ([],[])
    query = normalized[word_index]
    similarity = normalized @ query
    top_index = np.argsort(similarity)[::-1]
    return [idx2word[idx] for idx in top_index[top_index != word_index][:n]], similarity[top_index[top_index != word_index][:n]]

def most_similar_to_embedding(embedding, normalized, idx2word, used_idx, n=2):
    embedding = embedding / (np.linalg.norm(embedding) + 1e-12)
    similarity = normalized @ embedding
    top_index = np.argsort(similarity)[::-1]
    top_index = top_index[~np.isin(top_index, used_idx)][:n]
    return [idx2word[idx] for idx in top_index], similarity[top_index]

def perform_word_operations(words, operations, normalized, word2idx, idx2word, n=10):
    if len(words) != len(operations) + 1:
        print("Wrong amount of operations for amount of words")
        return ([],[])
    try:
        word_indices = [word2idx[w] for w in words]
    except KeyError as e:
        print(f"Word not found in vocabulary: {e}")
        return ([],[])
    query = normalized[word_indices]
    similar_embedding = query[0].copy()
    for embedding, operation in zip(query[1:],operations):
        if operation == "+":
            similar_embedding += embedding
        elif operation == "-":
            similar_embedding -= embedding
    return most_similar_to_embedding(similar_embedding, normalized, idx2word, word_indices,  n)



def find_similar_main(word, n = 10, name=None):
    suffix = f"_{name}" if name else ""
    with open(f"results/idx2word{suffix}.json", "r", encoding="utf-8") as f:
        idx2word = json.load(f)
    embeddings = np.load(f"results/embedding{suffix}.npy")
    word2idx = {w: i for i, w in enumerate(idx2word)}
    normalized = embeddings/(np.linalg.norm(embeddings, axis=1)[:,None]+1e-12)
    top_words, similarities = most_similar_to_word(word, normalized, word2idx, idx2word, n)
    for top_word, similarity in zip(top_words, similarities):
        print(f"{top_word} ----- {similarity:.4f}")

def operation_main(words, operations, name=None):
    suffix = f"_{name}" if name else ""
    with open(f"results/idx2word{suffix}.json", "r", encoding="utf-8") as f:
        idx2word = json.load(f)
    embeddings = np.load(f"results/embedding{suffix}.npy")
    word2idx = {w: i for i, w in enumerate(idx2word)}
    normalized = embeddings/(np.linalg.norm(embeddings, axis=1)[:,None]+1e-12)
    top_words, similarities = perform_word_operations(words, operations, normalized, word2idx, idx2word)
    for top_word, similarity in zip(top_words, similarities):
        print(f"{top_word} ----- {similarity:.4f}")


if __name__ == "__main__":
    import sys
    if "--word" in sys.argv:
        if len(sys.argv) == 5:
            find_similar_main(sys.argv[-3], int(sys.argv[-2]), sys.argv[-1])
        elif len(sys.argv) == 4:
            find_similar_main(sys.argv[-2], name = sys.argv[-1])
        elif len(sys.argv) == 3:
            find_similar_main(sys.argv[-1])
    elif "--operations" in sys.argv:
        # Usage: python test.py word1 word2 ... --operations op1 op2 ... [name]
        op_pos = sys.argv.index("--operations")
        words = sys.argv[1:op_pos]
        rest = sys.argv[op_pos + 1:]
        name = None
        if rest and rest[-1] not in ("+", "-"):
            name = rest[-1]
            rest = rest[:-1]
        operations = rest
        if not words:
            print("No words given before --operations")
        elif any(op not in ("+", "-") for op in operations):
            print(f"Invalid operations: {operations}. Only '+' and '-' are allowed")
        elif len(operations) != len(words) - 1:
            print(f"Expected {len(words) - 1} operations for {len(words)} words, got {len(operations)}")
        else:
            operation_main(words, operations, name)
