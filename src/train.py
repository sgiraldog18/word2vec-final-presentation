import numpy as np
from scipy.special import expit 

from config import LEARNING_RATE, EMBEDDING_DIM, EPOCHS, CHUNK_SIZE, BATCH_SIZE, SUBSAMPLING, SUBSAMPLING_TOL
from data import build_labels, add_negative_samples, load_text8, build_vocab, get_ids, subsampling_score, subsample

def sigmoid(x):
    """
    Compute the sigmoid function.

    Args:
        x (float or Numpy array): The input value(s).

    Returns:
        float or Numpy array: The sigmoid of the input value(s).
    """
    return 1 / (1 + np.exp(-x))

def error_sgns(label, embedding, context):
    """
    Compute the error for the Skip-gram with Negative Sampling (SGNS) model.
    Uses the formula: label - sigmoid(embedding dot context)

    Args:
        label (int: 0 or 1): The label.
        embedding (Numpy array): The embedding vector.
        context (Numpy array): The context vector.

    Returns:
        float: The computed error value.
    """
    # Ensure u and v are numpy arrays
    embedding = np.array(embedding)
    context = np.array(context)

    # Compute the error (lablel - sigmoid(u dot v)) 
    error_value = label - sigmoid(embedding @ context)

    return error_value


def batch_sgns(embedding, context, batch, learning_rate = LEARNING_RATE):
    """
    Perform training for one batch using the Skip-gram with Negative Sampling (SGNS) model.

    Args:
        embedding (Numpy array NxD): The embedding vector.
        context (Numpy array NxD): The context vector.
        batch (Numpy array Px3): The list of pairs (word, context, label) where label is (0 or 1).
        learning_rate (float): The learning rate for gradient descent.
    Returns:
        average loss
    Side effects:
        Updates the embedding and context vectors in place.
    """
    center_idx, context_idx, labels = batch[:,0], batch[:,1], batch[:,2].astype(np.float32)  # (Px1), (Px1), (Px1)
    
    E, C = embedding[center_idx], context[context_idx] # (PxD)
    scores = (E * C).sum(axis=1)  #(PxD) added on D direction => (Px1)
    error = labels - expit(scores)  #(P, )
    g = learning_rate * error[:,None]
    scatter_add(embedding, center_idx, g * C)
    scatter_add(context, context_idx, g * E)
    return (-np.log(1-np.abs(error)+1e-12)).mean()  # Return average loss

def scatter_add(matrix, idx, updates):
    """Same result as np.add.at(matrix, idx, updates), but much faster."""
    order = np.argsort(idx)                     # make repeated words neighbors
    idx_sorted = idx[order]
    updates_sorted = updates[order]
    starts = np.flatnonzero(np.r_[True, idx_sorted[1:] != idx_sorted[:-1]])  # start of each run
    matrix[idx_sorted[starts]] += np.add.reduceat(updates_sorted, starts, axis=0)

def train_sgns(max_tokens=None, epochs=EPOCHS, learning_rate=LEARNING_RATE, chunk_size=CHUNK_SIZE, batch_size=BATCH_SIZE, subsampling_tol = SUBSAMPLING_TOL):
    """
    Train the Skip-gram with Negative Sampling (SGNS) model for a specified number of epochs.

    Args:
        embedding (Numpy array NxD): The embedding vector.
        context (Numpy array NxD): The context vector.
        labels (Numpy array Px3): The list of pairs (word, context, label) where label is (0 or 1).
        epochs (int): The number of epochs to train for.
        learning_rate (float): The learning rate for gradient descent.

    Returns:
        embedding (Numpy array NxD): The trained embedding vector.
        context (Numpy array NxD): The trained context vector.
        word2idx (dict): The mapping from words to indices.
        idx2word (dict): The mapping from indices to words.
    """
    # load the text8 dataset
    tokens = load_text8(max_tokens=max_tokens)

    # Initialize vocab embeddings and context vectors for the current chunk
    word2idx, idx2word, freqs = build_vocab(tokens)
    keep_score = subsampling_score(freqs, subsampling_tol)
    embedding, context = initialize_embeddings(len(word2idx))

    for epoch in range(epochs):
        rng = np.random.default_rng()
        epoch_losses = []
        tokens_used = 0
        for start in range(0, len(tokens), chunk_size):
            print(f"parsing chunk {(start/len(tokens))*100}%")
            chunk_tokens = tokens[start:start + chunk_size]

            ids = get_ids(chunk_tokens, word2idx)
            if SUBSAMPLING:
                ids = subsample(ids, keep_score, rng)
                tokens_used += len(ids)
            positive_labels = build_labels(ids)
            batch_labels = add_negative_samples(positive_labels, freqs, rng=rng)
            batch_labels = batch_labels[rng.permutation(len(batch_labels))]  # Shuffle the labels

            # Train the model for the specified chunk
            batch_loss = []
            for b in range(0, len(batch_labels), batch_size):
                batch_loss.append(batch_sgns(embedding, context, batch_labels[b:b + batch_size], learning_rate))
            epoch_losses.append(np.mean(batch_loss))
        print(f"Epoch {epoch + 1}/{epochs}, Average Loss: {np.mean(epoch_losses):.4f}, Compression: {(tokens_used/len(tokens))*100}% of {len(tokens)}")

    return embedding, context, word2idx, idx2word

def initialize_embeddings(vocab_size, embedding_dim=EMBEDDING_DIM):
    """
    Initialize the embedding and context vectors with small random values.

    Args:
        vocab_size (int): The size of the vocabulary.
        embedding_dim (int): The dimensionality of the embedding vectors.

    Returns:
        tuple: A tuple containing the initialized embedding and context vectors.
    """
    # Initialize embeddings and context vectors with small random values
    embedding = np.random.uniform(-0.01, 0.01, (vocab_size, embedding_dim)).astype(np.float32)
    context = np.random.uniform(-0.01, 0.01, (vocab_size, embedding_dim)).astype(np.float32)
    
    return embedding, context

import os
import time
import json
def testMain(tokens=None, name=None):
    """
    Test the training of the Skip-gram with Negative Sampling (SGNS) model on a small dataset.
    """
    start_time = time.time()
    embedding, context, word2idx, idx2word = train_sgns(max_tokens=tokens)
    end_time = time.time()
    print(f"Training time: {end_time - start_time:.2f} seconds")
    print("Training completed.")
    print(f"Embedding shape: {embedding.shape}")
    print(f"Context shape: {context.shape}")
    print(f"Vocabulary size: {len(word2idx)}")
    os.makedirs("results", exist_ok=True)
    suffix = f"_{name}" if name else ""
    np.save(f"results/embedding{suffix}.npy", embedding)
    with open(f"results/idx2word{suffix}.json", "w", encoding="utf-8") as f:
        json.dump(idx2word, f)

import cProfile
import pstats

def profileMain():
    """Profile a short training run and print where the time goes."""
    profiler = cProfile.Profile()
    profiler.enable()
    train_sgns(max_tokens=10000, epochs=2)      # 2 epochs is enough, profiling slows things down
    profiler.disable()

    stats = pstats.Stats(profiler)
    print("\n=== Top 20 by cumulative time (function + everything it calls) ===")
    stats.sort_stats("cumulative").print_stats(20)
    print("\n=== Top 15 by own time (inside the function itself) ===")
    stats.sort_stats("tottime").print_stats(15)

def profileLinesMain():
    """Line-by-line timing for the main functions."""
    from line_profiler import LineProfiler

    lp = LineProfiler()
    lp.add_function(batch_sgns)
    lp.add_function(build_labels)
    lp.add_function(add_negative_samples)

    profiled_train = lp(train_sgns)
    profiled_train(max_tokens=10000, epochs=2)
    lp.print_stats()

if __name__ == "__main__":
    import sys
    if "--profile" in sys.argv:
        profileMain()
    elif "--lines" in sys.argv:
            profileLinesMain()
    elif len(sys.argv) > 1:
        testMain(int(sys.argv[-2]), sys.argv[-1])
    else:
        testMain()