# Cerveau → Monde

Lire dans l'EEG ce qu'une personne voit, puis générer en direct un monde dans lequel on peut avancer.

```
EEG (électrodes sur la tête)
   → modèle cerveau (NeuroPlato, REVE, Meta UBM)
   → « description » de ce que la personne voit (un vecteur de nombres, langage de CLIP)
   → world model (Alaya-EVOKE)
   → monde généré image par image, où l'on avance au clavier
```

Plus tard : l'imagination, puis les rêves.

## Où on en est

| Étape | État |
|---|---|
| 1. NeuroPlato testé sur le Mac (exemple inclus, 1 personne, 24 images) | fait |
| 2. Test complet (200 images × 10 personnes) + REVE et Meta adaptés, sur le cluster | à faire |
| 3. Garder le meilleur modèle cerveau | à faire |
| 4. EVOKE sur une H200, branché au cerveau par le texte | à faire |
| 5. Module propre dans EVOKE qui lit directement la description | à faire |
| 6. Casque, calibration, direct | plus tard |
| 7. Imagination, rêves | bonus |

### Premier résultat : NeuroPlato sur le Mac

Le modèle reçoit le signal du cerveau et doit retrouver l'image vue parmi 200 (au hasard : 0,5 %).

| Ce que le modèle reçoit | Bonne image 1re | Dans les 5 premières |
|---|---|---|
| 1 seule vue (comme en direct) | 25 à 33 % | 58 à 67 % |
| moyenne de 4 vues | 67 % | 96 % |
| moyenne de 80 vues | 96 % | 100 % |
| signaux mélangés (contrôle anti-triche) | 0 à 4 % | 0 à 8 % |

Données : exemple `things-eeg2/sub-01` fourni avec NeuroPlato (24 images). Script : [`scripts/neuroplato_test_mac.py`](scripts/neuroplato_test_mac.py).

## Choix déjà faits

- **Modèle cerveau de référence : NeuroPlato** (déc. 2026, Apache-2.0). Le plus fort annoncé en vision, mais on ne peut que l'utiliser : son code d'entraînement n'est pas publié.
- **Modèles qu'on adapte nous-mêmes : REVE** (équipe BRAIN, IMT Atlantique) **et Universal Brain Model de Meta**. Tout leur code d'entraînement est publié.
- **World model : Alaya-EVOKE / Evoke-Turbo** (Apache-2.0, 14 milliards de paramètres). Le meilleur en qualité et en stabilité sur le seul banc d'essai indépendant (WBench-Long). Son texte de consigne peut changer toutes les 1,5 s, et ses scripts d'entraînement sont publiés.
- **Écartés** : HY-World de Tencent (sa licence exclut l'Union européenne), Atlas de World Labs (payant, poids pas encore sortis), entraîner un world model de zéro (moins beau que l'existant, et pas la partie nouvelle du projet).

## Contenu du dépôt

- [`CLAUDE.md`](CLAUDE.md) : le contexte et les règles pour Claude sur le cluster.
- [`PROMPT.md`](PROMPT.md) : le message à coller pour lancer le travail sur le cluster.
- [`docs/recherche/`](docs/recherche/) : les notes de recherche sources (modèles cerveau, world models, Tesla Reality View, World Labs…).
- [`scripts/`](scripts/) : les scripts de test.

Les données, les poids et les environnements Python ne sont jamais mis dans le dépôt.
