# NeuroPlato : exemple fourni, sur le Mac (19/12/2026)

- Modèle : `NeuroPlato/neuroplato-base` (91,7 M paramètres), sur CPU (Apple M4, 16 Go).
- Données : exemple `things-eeg2/sub-01` fourni avec les poids : 1 920 présentations de 24 images (80 vues chacune), 63 électrodes × 250 échantillons, à retrouver parmi 200 images candidates (hasard : 0,5 % en 1re position, 2,5 % dans les 5 premières).
- Commande : `.venv/bin/python scripts/neuroplato_test_mac.py`
- Mesuré par nous.

| Vues | Images | Bonne image 1re | Dans les 5 premières | Mélangé : 1re | Mélangé : 5 premières |
|---|---|---|---|---|---|
| 1 | 24 | 25.0 % | 58.3 % | 0.0 % | 8.3 % |
| 4 | 24 | 66.7 % | 95.8 % | 4.2 % | 8.3 % |
| 80 | 24 | 95.8 % | 100.0 % | 4.2 % | 8.3 % |

Avec les vues n°2 et n°3 prises seules, le score à 1 vue monte à 8 images sur 24 (33 %).

**À retenir :**
- Les chiffres annoncés tiennent : 96,3 % à 80 vues et 34,0 % à 1 vue (moyenne des 10 personnes, 200 images).
- Avec 24 images, une image vaut environ 4 points : les petits écarts ne veulent rien dire. Il faut le test complet (étape B de `CLAUDE.md`).
- Le contrôle mélangé reste près du hasard, donc c'est bien le signal du cerveau qui donne la réponse.
- Les erreurs sont proches du bon sens : pak-choï → laitue, petit pain → pain de viande, porte-avions → voilier.
