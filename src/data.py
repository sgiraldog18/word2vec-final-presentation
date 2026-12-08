import zipfile
from collections import Counter
import numpy as np

from config import WINDOW_SIZE, MIN_FREQ_COUNT, NEGATIVE_SAMPLES, SUBSAMPLING_TOL

def load_text8(max_tokens=None):
    """Load the text8 dataset."""
    text = zipfile.ZipFile("text8.zip").read("text8").decode()
    if max_tokens is not None:
        tokens = text.split(None, max_tokens)
        tokens = tokens[:max_tokens]
    else:
        tokens = text.split()
    return tokens


def build_vocab(tokens, min_count=MIN_FREQ_COUNT):
    counts = Counter(tokens)
    idx2word = [w for w, c in counts.items() if c >= min_count]
    word2idx = {w: i for i, w in enumerate(idx2word)}
    freqs = np.array([counts[w] for w in idx2word], dtype=np.float64)
    return word2idx, idx2word, freqs

def get_ids(tokens, word2idx):
    return [word2idx[word] for word in tokens if word in word2idx]

def build_labels(ids, window_size=WINDOW_SIZE):
    labels = -1 * np.ones((len(ids), 2 * window_size, 3), dtype=np.int32)  # (target_word_idx, context_word_idx, label)
    for i, word_idx in enumerate(ids):
        start = max(0, i - window_size)
        end = min(len(ids), i + window_size + 1)
        k = 0
        for j in range(start, end):
            if i != j:
                context_word_idx = ids[j]
                labels[i,k] = (word_idx, context_word_idx, 1)  # Positive sample
                k += 1
    flat = labels.reshape(-1, 3)
    return flat[flat[:, 0] != -1]

def add_negative_samples(labels, freqs, num_negatives=NEGATIVE_SAMPLES, rng=None):
    """For each positive (center, context) row, draw num_negatives noise rows. add them to the labels array and return the new array."""
    rng = rng or np.random.default_rng()
    probabilities = freqs ** 0.75
    probabilities /= probabilities.sum()
    vocab_size = len(probabilities)

    centers = labels[:, 0]
    contexts = labels[:, 1]
    n = len(centers)

    negatives = rng.choice(vocab_size, size=(n, num_negatives), p=probabilities)

    handle_clashes(rng, probabilities, vocab_size, contexts, negatives)

    negative_labels = build_negative_labels(centers, negatives, num_negatives)
    
    return np.vstack([labels, negative_labels])

def handle_clashes(rng, probabilities, vocab_size, contexts, negatives):
    """Ensure that negative samples do not clash with the positive context words."""
    clashes = (negatives == contexts[:, None])
    while clashes.any():
        negatives[clashes] = rng.choice(vocab_size, size=clashes.sum(), p=probabilities)
        clashes = (negatives == contexts[:, None])

def build_negative_labels(centers, negatives, num_negatives):
    n = len(centers)
    negative_labels = np.empty((n * num_negatives, 3), dtype=np.int32)
    negative_labels[:, 0] = np.repeat(centers, num_negatives)
    negative_labels[:, 1] = negatives.flatten()
    negative_labels[:, 2] = 0  # Negative samples have label 0
    return negative_labels

def subsampling_score(freq, tol=SUBSAMPLING_TOL):
    probabilities = freq / freq.sum()
    return np.minimum(np.sqrt(tol/probabilities), 1)

def subsample(indices_list, keep_score, rng=None):
    rng = rng or np.random.default_rng()
    indices_array = np.asarray(indices_list)
    keep = rng.random(indices_array.size) < keep_score[indices_array]
    #keep = [random[i] < keep_score[idx] for i, idx in enumerate(indices_array)]
    return indices_array[keep]

def main():
    tokens = ["the", "cat", "sat", "on", "the", "mat"]
    word2idx, idx2word, freqs = build_vocab(tokens, min_count=1)
    print(word2idx)  # expect the=0, cat=1, sat=2, on=3, mat=4

    # Window 1: expect 10 rows
    labels = build_labels(tokens, word2idx, window_size=1)
    training_labels = add_negative_samples(labels, freqs, num_negatives=1, rng=np.random.default_rng(0))
    print(training_labels)
    assert labels.shape == (10, 3), labels.shape
    assert (labels[:, 2] == 1).all()          # every row is a positive
    assert (labels != -1).all()               # no padding left over

    assert training_labels.shape == (20, 3), training_labels.shape
    assert (training_labels[:, 2] == 1).sum() == 10
    assert (training_labels[:, 2] == 0).sum() == 10


def test_subsample():
    rng = np.random.default_rng(0)
    ids = np.array([0] * 90000 + [1] * 9990 + [2] * 10)
    freqs = np.array([90000, 9990, 10], dtype=np.float64)   # f = 0.9, 0.0999, 0.0001
    keep_score = subsampling_score(freqs, tol=1e-3)
    out = subsample(ids, keep_score, rng)
    kept = np.bincount(out, minlength=3) / np.array([90000, 9990, 10])
    print(keep_score)    # expected: about [0.033, 0.100, 1.0]
    print(kept)          # should be close to that

if __name__ == "__main__":
    test_subsample()