# Sequence models

Use a clean environment with PyTorch. Run from this directory. Provide a UTF-8 corpus you have permission to use. Keep text, model checkpoints and logs local.

~~~sh
python -m pip install torch
python transformer.py --smoke
python char_gru.py tiny.txt --epochs 5 --length 120
~~~

The smoke check uses synthetic tokens, a small CPU configuration and one backward pass. The GRU learns its vocabulary from the corpus and saves char_gru.pt. It carries detached hidden state across windows of 100 characters.

For the larger model, install the extra dependencies and put at least 257 GPT-2 tokens in tiny.txt. First use of tiktoken may fetch vocabulary data.

~~~sh
python -m pip install tiktoken matplotlib tensorboard
python transformer.py --steps 20
python transformer.py --generate
tensorboard --logdir runs
~~~

The full configuration uses 512-dimensional embeddings, eight heads, four layers per stack and a batch of 64. Reduce BATCH_SIZE for limited memory. The decoder sees only shifted targets under a causal mask. Generation begins with the same start token as training. A second invocation resumes from the local checkpoint. Twenty updates are a pipeline exercise. No language quality benchmark is claimed.
