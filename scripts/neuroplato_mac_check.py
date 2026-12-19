"""Check NeuroPlato on its bundled example (things-eeg2/sub-01), with the shuffled control.

The model gets the brain signal and must find the image the person saw among 200 (chance: 0.5 %).
- "1 viewing": the signal from a single time the person saw the image.
- "k viewings": the average of the descriptions from k times they saw the same image.
- Shuffled control: each signal is paired with a wrong image; the score must fall to chance.

Install (in a separate folder):
    git clone https://github.com/NeuroPlato/NeuroPlato.git
    uv venv --python 3.11 .venv
    uv pip install --python .venv/bin/python "./NeuroPlato[demo]"
Run:
    .venv/bin/python scripts/neuroplato_mac_check.py
The weights (about 1 GB with the examples) are downloaded from Hugging Face on first run.
"""
import torch
import neuroplato as npl
from neuroplato.data import load_example


def score(model, ex, reps, seed=0):
    """Top-1 and top-5 using the first `reps` viewings of each image, plus the shuffled control."""
    sel = ex.trial_rep < reps
    z = model.embed_brain(ex.trials[sel], ex.source)
    queries, labels = npl.pool(z, ex.trial_image[sel])
    ranks = npl.rank_of(queries, ex.gallery_z, labels)
    g = torch.Generator().manual_seed(seed)
    shuffled = labels[torch.randperm(len(labels), generator=g)]
    ranks_null = npl.rank_of(queries, ex.gallery_z, shuffled)
    pct = lambda x: 100.0 * x.float().mean().item()
    return len(ranks), pct(ranks == 0), pct(ranks < 5), pct(ranks_null == 0), pct(ranks_null < 5)


def main():
    model = npl.NeuroPlato.from_pretrained()
    ex = load_example("things-eeg2/sub-01")
    print("| Viewings | Images | Right image 1st | In top 5 | Shuffled: 1st | Shuffled: top 5 |")
    print("|---|---|---|---|---|---|")
    for reps in (1, 4, 80):
        n, t1, t5, n1, n5 = score(model, ex, reps)
        print(f"| {reps} | {n} | {t1:.1f} % | {t5:.1f} % | {n1:.1f} % | {n5:.1f} % |")


if __name__ == "__main__":
    main()
