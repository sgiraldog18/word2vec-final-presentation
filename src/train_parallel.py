"""
Parallel SGNS training with "Hogwild" updates.

Several worker processes train on different parts of the corpus at the same
time. They all update the SAME embedding and context matrices, which live in
shared memory, without any locks. Each update only touches a few rows, so two
workers rarely write the same row at the same moment, and when they do, the
lost update doesn't hurt much. This is how the original word2vec C code runs
on several threads.

Notes:
- We use processes, not threads, because Python's GIL would stop threads
  from running the numpy-heavy Python code in parallel.
- On Windows, new processes start from scratch ("spawn"), so each worker
  re-opens the shared matrices by name and memory-maps the word ids from a
  .npy file instead of receiving copies of them.
- Results are not exactly reproducible: the order of updates changes from
  run to run.

Usage (from the repo root, like train.py):
    python src/train_parallel.py 5000000 5M_parallel
    python src/train_parallel.py 5000000 5M_parallel --workers 8
"""
import argparse
import json
import os
import tempfile
import time
from multiprocessing import Process, shared_memory

import numpy as np

from config import (LEARNING_RATE, EPOCHS, CHUNK_SIZE, BATCH_SIZE,
                    SUBSAMPLING, SUBSAMPLING_TOL, NUM_WORKERS)
from data import (load_text8, build_vocab, get_ids, build_labels,
                  add_negative_samples, subsampling_score, subsample)
from train import batch_sgns, initialize_embeddings


def create_shared_array(values):
    """Copy a numpy array into a new shared-memory block. Returns (block, array)."""
    block = shared_memory.SharedMemory(create=True, size=values.nbytes)
    array = np.ndarray(values.shape, dtype=values.dtype, buffer=block.buf)
    array[:] = values
    return block, array


def open_shared_array(name, shape, dtype=np.float32):
    """Open a shared-memory block created by another process. Returns (block, array)."""
    block = shared_memory.SharedMemory(name=name)
    array = np.ndarray(shape, dtype=dtype, buffer=block.buf)
    return block, array


def worker(worker_id, num_workers, ids_path, freqs_path, embedding_name, context_name,
           shape, epochs, learning_rate, chunk_size, batch_size, subsampling_tol):
    """Train on this worker's share of the corpus, updating the shared matrices in place."""
    # Open the shared matrices: writes here are seen by every other worker.
    embedding_block, embedding = open_shared_array(embedding_name, shape)
    context_block, context = open_shared_array(context_name, shape)

    # Memory-map the ids instead of loading a copy, and take this worker's slice.
    ids = np.load(ids_path, mmap_mode="r")
    start = len(ids) * worker_id // num_workers
    end = len(ids) * (worker_id + 1) // num_workers
    my_ids = ids[start:end]

    freqs = np.load(freqs_path)
    keep_score = subsampling_score(freqs, subsampling_tol)
    rng = np.random.default_rng()

    # Same training loop as train_sgns in train.py, just on my_ids.
    for epoch in range(epochs):
        epoch_losses = []
        tokens_used = 0
        for chunk_start in range(0, len(my_ids), chunk_size):
            chunk_ids = np.asarray(my_ids[chunk_start:chunk_start + chunk_size])
            if SUBSAMPLING:
                chunk_ids = subsample(chunk_ids, keep_score, rng)
                tokens_used += len(ids)
            positive_labels = build_labels(chunk_ids)
            batch_labels = add_negative_samples(positive_labels, freqs, rng=rng)
            batch_labels = batch_labels[rng.permutation(len(batch_labels))]  # Shuffle the labels

            batch_loss = []
            for b in range(0, len(batch_labels), batch_size):
                batch_loss.append(batch_sgns(embedding, context, batch_labels[b:b + batch_size], learning_rate))
            epoch_losses.append(np.mean(batch_loss))
        print(f"[worker {worker_id}] Epoch {epoch + 1}/{epochs}, Average Loss: {np.mean(epoch_losses):.4f}, Compression: {(tokens_used/len(ids))*100}% of {len(ids)}", flush=True)

    # Drop the numpy views before closing the blocks they point into.
    del embedding, context, ids, my_ids
    embedding_block.close()
    context_block.close()


def train_sgns_parallel(max_tokens=None, num_workers=NUM_WORKERS, epochs=EPOCHS,
                        learning_rate=LEARNING_RATE, chunk_size=CHUNK_SIZE,
                        batch_size=BATCH_SIZE, subsampling_tol=SUBSAMPLING_TOL):
    """
    Train SGNS with several worker processes sharing one model (Hogwild).

    Returns:
        embedding (Numpy array NxD), context (Numpy array NxD), word2idx (dict), idx2word (list)
    """
    # 1. Load the corpus and vocabulary once, in the main process.
    tokens = load_text8(max_tokens=max_tokens)
    word2idx, idx2word, freqs = build_vocab(tokens)
    ids = np.array(get_ids(tokens, word2idx), dtype=np.int32)
    del tokens  # not needed anymore, workers only use the ids

    # 2. Put the starting matrices in shared memory.
    start_embedding, start_context = initialize_embeddings(len(word2idx))
    embedding_block, embedding = create_shared_array(start_embedding)
    context_block, context = create_shared_array(start_context)

    try:
        with tempfile.TemporaryDirectory() as tmp:
            # 3. Save ids and freqs to files the workers can open.
            ids_path = os.path.join(tmp, "ids.npy")
            freqs_path = os.path.join(tmp, "freqs.npy")
            np.save(ids_path, ids)
            np.save(freqs_path, freqs)

            # 4. Start the workers and wait for all of them to finish.
            workers = [
                Process(target=worker, args=(i, num_workers, ids_path, freqs_path,
                                             embedding_block.name, context_block.name,
                                             embedding.shape, epochs, learning_rate,
                                             chunk_size, batch_size, subsampling_tol))
                for i in range(num_workers)
            ]
            for p in workers:
                p.start()
            for p in workers:
                p.join()
            if any(p.exitcode != 0 for p in workers):
                raise RuntimeError("A worker process failed, see the error above.")

        # 5. Copy the result out of shared memory before freeing it.
        final_embedding, final_context = embedding.copy(), context.copy()
    finally:
        del embedding, context
        for block in (embedding_block, context_block):
            block.close()
            block.unlink()

    return final_embedding, final_context, word2idx, idx2word


def main():
    parser = argparse.ArgumentParser(description="Hogwild parallel SGNS training on text8.")
    parser.add_argument("max_tokens", type=int, nargs="?", default=None, help="tokens to use (default: all)")
    parser.add_argument("name", nargs="?", default=None, help="suffix for the files saved in results/")
    parser.add_argument("--workers", type=int, default=NUM_WORKERS, help="number of worker processes")
    args = parser.parse_args()

    start_time = time.time()
    embedding, context, word2idx, idx2word = train_sgns_parallel(max_tokens=args.max_tokens,
                                                                 num_workers=args.workers)
    print(f"Training time: {time.time() - start_time:.2f} seconds with {args.workers} workers")
    print(f"Embedding shape: {embedding.shape}, Vocabulary size: {len(word2idx)}")

    # Save in the same format as train.py so test.py can load it.
    os.makedirs("results", exist_ok=True)
    suffix = f"_{args.name}" if args.name else ""
    np.save(f"results/embedding{suffix}.npy", embedding)
    with open(f"results/idx2word{suffix}.json", "w", encoding="utf-8") as f:
        json.dump(idx2word, f)


# The guard is required on Windows: each worker re-imports this file on startup.
if __name__ == "__main__":
    main()
