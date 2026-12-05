import numpy as np

from config import LEARNING_RATE, EMBEDDING_DIM, EPOCHS, CHUNK_SIZE
from data import build_labels, add_negative_samples, load_text8, build_vocab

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


def epoch_sgns(embedding, context, labels, learning_rate = LEARNING_RATE):
    """
    Perform one epoch of training for the Skip-gram with Negative Sampling (SGNS) model.

    Args:
        embedding (Numpy array NxD): The embedding vector.
        context (Numpy array NxD): The context vector.
        labels (Numpy array Px3): The list of pairs (word, context, label) where label is (0 or 1).
        learning_rate (float): The learning rate for gradient descent.
    Returns:
        None
    Side effects:
        Updates the embedding and context vectors in place.
    """
    total_loss = 0.0
    for word_idx, context_word_idx, label in labels:
        # Compute the error
        error_value = error_sgns(label, embedding[word_idx], context[context_word_idx])

        total_loss += -np.log(1 - abs(error_value) + 1e-12)   # 1e-12 avoids log(0)

        # Update the embedding and context vectors using gradient descent
        previous_embedding = embedding[word_idx].copy()
        embedding[word_idx] += learning_rate * error_value * context[context_word_idx]
        context[context_word_idx] += learning_rate * error_value * previous_embedding
    return total_loss/len(labels)  # Return average loss per label

def train_sgns(max_tokens=None, epochs=EPOCHS, learning_rate=LEARNING_RATE, chunk_size=CHUNK_SIZE):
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
    embedding, context = initialize_embeddings(len(word2idx))

    # Split the tokens into chunks of 100,000 and build the vocabulary and labels for each chunk
    for epoch in range(epochs):
        epoch_losses = []
        for start in range(0, len(tokens), chunk_size):
            chunk_tokens = tokens[start:start + chunk_size]
            
            positive_labels = build_labels(chunk_tokens, word2idx)
            training_labels = add_negative_samples(positive_labels, freqs)
            training_labels = training_labels[np.random.permutation(len(training_labels))]  # Shuffle the labels

            # Train the model for the specified chunk
            epoch_losses.append(epoch_sgns(embedding, context, training_labels, learning_rate))
        print(f"Epoch {epoch + 1}/{epochs}, Average Loss: {np.mean(epoch_losses):.4f}")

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
    embedding = np.random.uniform(-0.01, 0.01, (vocab_size, embedding_dim))
    context = np.random.uniform(-0.01, 0.01, (vocab_size, embedding_dim))
    
    return embedding, context

import time
def testMain():
    """
    Test the training of the Skip-gram with Negative Sampling (SGNS) model on a small dataset.
    """
    start_time = time.time()
    embedding, context, word2idx, idx2word = train_sgns(max_tokens=10000)
    end_time = time.time()
    print(f"Training time: {end_time - start_time:.2f} seconds")
    print("Training completed.")
    print(f"Embedding shape: {embedding.shape}")
    print(f"Context shape: {context.shape}")
    print(f"Vocabulary size: {len(word2idx)}")

if __name__ == "__main__":
    testMain()