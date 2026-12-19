"""Test de NeuroPlato sur l'exemple fourni (things-eeg2/sub-01), avec le contrôle anti-triche.

Le modèle reçoit le signal du cerveau et doit retrouver l'image vue parmi 200 (hasard : 0,5 %).
- « 1 vue » : le signal d'une seule fois où la personne a vu l'image.
- « k vues » : moyenne des descriptions de k fois où elle a vu la même image.
- Anti-triche : on associe chaque signal à une mauvaise image ; le score doit tomber au hasard.

Installation (dans un dossier à part) :
    git clone https://github.com/NeuroPlato/NeuroPlato.git
    uv venv --python 3.11 .venv
    uv pip install --python .venv/bin/python "./NeuroPlato[demo]"
Lancer :
    .venv/bin/python scripts/neuroplato_test_mac.py
Les poids (~1 Go avec les exemples) sont téléchargés depuis Hugging Face au premier lancement.
"""
import torch
import neuroplato as npl
from neuroplato.data import load_example


def score(model, ex, reps, seed=0):
    """Top-1 et top-5 en gardant les `reps` premières vues de chaque image, plus le contrôle mélangé."""
    sel = ex.trial_rep < reps
    z = model.embed_brain(ex.trials[sel], ex.source)
    queries, labels = npl.pool(z, ex.trial_image[sel])
    ranks = npl.rank_of(queries, ex.gallery_z, labels)
    g = torch.Generator().manual_seed(seed)
    shuffled = labels[torch.randperm(len(labels), generator=g)]
    ranks_null = npl.rank_of(queries, ex.gallery_z, shuffled)
    n = len(ranks)
    pct = lambda x: 100.0 * x.float().mean().item()
    return n, pct(ranks == 0), pct(ranks < 5), pct(ranks_null == 0), pct(ranks_null < 5)


def main():
    model = npl.NeuroPlato.from_pretrained()
    ex = load_example("things-eeg2/sub-01")
    print("| Vues | Images | Bonne image 1re | Dans les 5 premières | Mélangé : 1re | Mélangé : 5 premières |")
    print("|---|---|---|---|---|---|")
    for reps in (1, 4, 80):
        n, t1, t5, n1, n5 = score(model, ex, reps)
        print(f"| {reps} | {n} | {t1:.1f} % | {t5:.1f} % | {n1:.1f} % | {n5:.1f} % |")


if __name__ == "__main__":
    main()
