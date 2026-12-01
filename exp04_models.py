"""Experiment 4: model shapes, each with its own causal mode and K/V heads.

    python exp04_models.py --flash fa1     (venv_fa1; GQA models are recorded as unsupported)
    python exp04_models.py --flash fa2     (venv_fa2)

Results: results/<flash>_models.csv (the experiment column holds the model name)
"""
from exp_common import main
from measure import run_pair

NAME = "models"


def run(session):
    """Experiment 4: model shapes, each with its own causal mode and K/V heads."""
    # Shape of ONE attention layer of each model: (heads, kv_heads, head dim, causal, max length).
    models = {
        "bert-base": (12, 12, 64, False, 512),
        "modernbert-base": (12, 12, 64, False, 8192),
        "gpt2-small": (12, 12, 64, True, 1024),
        "gpt2-xl": (25, 25, 64, True, 1024),
        "llama2-7b": (32, 32, 128, True, 4096),
        "llama2-13b": (40, 40, 128, True, 4096),
        "llama2-70b": (64, 8, 128, True, 4096),
        "llama3.1-8b": (32, 8, 128, True, 131072),
        "llama3.1-70b": (64, 8, 128, True, 131072),
        "llama3.1-405b": (128, 8, 128, True, 131072),
    }
    seqlens = (512, 1024, 4096, 16384, 65536, 131072)  # those up to the model's maximum
    batches = (1, 8)
    for model, (heads, kv_heads, dim, causal, max_len) in models.items():
        for seqlen in seqlens:
            if seqlen > max_len:
                continue
            for batch in batches:
                run_pair(session, model, batch=batch, seqlen=seqlen, heads=heads, dim=dim,
                         causal=causal, kv_heads=kv_heads, tile="default")


if __name__ == "__main__":
    main(NAME, run)
