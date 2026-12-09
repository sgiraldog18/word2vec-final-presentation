from pathlib import Path

LEARNING_RATE = 0.025
EMBEDDING_DIM = 300
EPOCHS = 6
CHUNK_SIZE = 100000
BATCH_SIZE = 2048



WINDOW_SIZE = 5
NEGATIVE_SAMPLES = 7
MIN_FREQ_COUNT = 5
SUBSAMPLING_TOL = 10e-5

SUBSAMPLING = True

NUM_WORKERS = 4  # processes used by train_parallel.py

All_NAMES = ["1M", "1M_subsampling", "1M_heavy", "1M_parallel", "5M", "5M_subsampling", "5M_parallel", "full", "full_parallel", "full_heavy"]
MODEL_NAMES = ["5M", "5M_subsampling", "5M_parallel", "full", "full_parallel", "full_heavy"]   # files: results/embedding_<name>.npy
RESULTS_DIR = Path("results")
TOP_N = 10                  # neighbors shown per word
SHOW_NEIGHBORS = True       # set False to skip the long neighbor printout
COMMON_ONLY = True          # score only on words/questions that EVERY model knows (fair comparison)
WORDSIM_PATH = None         # None = look for the copy bundled with gensim, or give a path
GOOGLE_PATH = None          # same, for questions-words.txt
GOOGLE_MUL = True           # 3CosMul on the Google set costs ~3x the time; False skips it
SAVE_LOG = True             # append the summary to results/eval_log.csv
LOG_PATH = RESULTS_DIR / "eval_log.csv"
