# CLAUDE.md : projet Cerveau → Monde

Tu travailles sur le cluster Slurm de l'école avec Reda, étudiant ingénieur. Ce fichier donne tout le contexte. Lis aussi `README.md` et les notes de `docs/recherche/` avant de commencer.

## Le projet

Lire dans l'EEG ce qu'une personne voit, puis générer en direct un monde dans lequel on peut avancer.

```
EEG → modèle cerveau → « description » de l'image vue (vecteur) → world model → monde généré en direct
```

Le point clé : la « description » sert de point de rendez-vous. Les deux moitiés s'entraînent séparément, sans casque :
- **côté cerveau**, sur des données publiques de gens qui regardent des images (THINGS-EEG2) ;
- **côté monde**, sur des vidéos ordinaires, en calculant la description à partir des images de la vidéo elle-même.

À la démo, on remplace la description calculée sur l'image par celle qui sort du cerveau. Plus tard : le casque, l'imagination, puis les rêves (personne n'a encore décodé de rêve depuis l'EEG).

## Comment parler à Reda

- En **français**, simplement. Il découvre l'EEG : explique chaque étape avec des mots simples, sans jargon non expliqué.
- **Jamais de durées** (« 1 semaine », « 3 à 6 semaines »…). Donne l'ordre des étapes et ce qu'on obtient à chaque étape, pas le temps que ça prend.
- Quand il y a plusieurs options : un **classement court et simple**, chaque option testable seule. Pas de longue liste brute.
- **Pas de LaTeX** : formules en texte simple ou Unicode.
- Avant une action lourde ou irréversible (gros téléchargement, job sur beaucoup de GPU, suppression), dis ce que tu vas faire et attends son accord.

## Règles du dépôt

- **Ne jamais pousser** de clés, jetons ou secrets, ni de données EEG, de poids de modèles, de checkpoints, d'environnements Python ou de gros fichiers. Le `.gitignore` les exclut déjà : garde-le à jour.
- Les données et poids vont dans un dossier de travail du cluster (hors dépôt) ; vérifie l'espace disque et les quotas avant de télécharger.
- Résultats : petits tableaux en Markdown dans `resultats/`, avec la commande exacte, le modèle, la séparation train/test et la date.

## Le matériel

Sur le cluster, Reda peut utiliser **3 H100, 2 L40S, peut-être 2 H200, et des RTX**. Regarde les partitions avec `sinfo`, et lance les gros calculs en jobs `sbatch`, jamais sur le nœud de connexion.

Répartition prévue :
- **RTX ou L40S** : les modèles cerveau (moins de 400 millions de paramètres).
- **H100 (+ H200)** : l'entraînement du module qui relie le cerveau à EVOKE.
- **1 H200** : EVOKE pour la démo (environ 17 images/s, presque en direct ; il faut 5 H200 pour le direct parfait).

## Les choix déjà faits (et pourquoi)

| Rôle | Choix | Pourquoi | Liens |
|---|---|---|---|
| Modèle cerveau de référence | **NeuroPlato** base (91,7 M, Apache-2.0, déc. 2026) | Spécialisé vision, le meilleur annoncé. Mais **inférence seulement** : le code d'entraînement sortira « après acceptation du papier ». | [GitHub](https://github.com/NeuroPlato/NeuroPlato), [HF](https://huggingface.co/NeuroPlato/neuroplato-base), [papier](https://arxiv.org/abs/2612.24909) |
| Modèle cerveau qu'on adapte n°1 | **REVE** (équipe BRAIN, IMT Atlantique) | Code complet : pré-entraînement (`src/train.py`) et adaptation (`src/dt.py`, modes `lp`, `ft`, `lp+ft`). Accepte n'importe quelle disposition d'électrodes. Probablement l'équipe de l'école : on peut leur parler. | [GitHub](https://github.com/elouayas/reve_eeg), [HF](https://huggingface.co/brain-bzh/reve-base) |
| Modèle cerveau qu'on adapte n°2 | **Universal Brain Model** de Meta (code MIT, poids CC BY-NC 4.0, déc. 2026) | 1er sur NeuralBench-EEG. Pendant son pré-entraînement, il a déjà appris à prédire les descriptions DINOv2 des images vues. Pré-entraînement déjà prévu pour Slurm. | [GitHub](https://github.com/facebookresearch/universal-brain), [HF](https://huggingface.co/facebook/universal-brain-base) |
| Banc de comparaison | **NeuralBench** (Meta, MIT) | Contient déjà la tâche EEG → image (THINGS-EEG2) et sait comparer les modèles figés, avec une sortie greffée, ou réentraînés. | [GitHub](https://github.com/facebookresearch/neuroai/tree/main/neuralbench-repo) |
| World model | **Alaya-EVOKE / Evoke-Turbo** (14 Md, Apache-2.0, août-sept. 2026) | Meilleure qualité et stabilité sur une heure (WBench-Long). Consigne remplaçable toutes les 1,5 s. Scripts d'entraînement publiés. 384×640 à 24 images/s. | [GitHub](https://github.com/AlayaLab/Evoke), [HF](https://huggingface.co/AlayaLab/Evoke-Turbo) |
| World model de secours | WorldCrafter (TencentARC, licence académique), ABot-World Iris (5 Md, 1 GPU), Waypoint-1.5 (1,2 Md, 1 GPU) | Plus légers ou moins complets. | voir `docs/recherche/world_models_recents.md` |

**Écartés :** HY-World (toutes versions) : la licence exclut l'Union européenne, donc interdit en France. Atlas (World Labs) : payant, poids annoncés « début 2027 ». Un world model entraîné de zéro : moins beau que l'existant, et ce n'est pas la partie nouvelle du projet.

## Ce qui est déjà fait

NeuroPlato a été testé sur le Mac de Reda avec l'exemple fourni (`things-eeg2/sub-01`, 24 images à retrouver parmi 200, hasard = 0,5 %) :

| Ce que le modèle reçoit | Bonne image 1re | Dans les 5 premières |
|---|---|---|
| 1 seule vue | 25 à 33 % | 58 à 67 % |
| moyenne de 4 vues | 67 % | 96 % |
| moyenne de 80 vues | 96 % | 100 % |
| signaux mélangés (anti-triche) | 0 à 4 % | 0 à 8 % |

Sa sortie est un vecteur de 1 024 nombres, dans l'espace de l'encodeur d'images OpenCLIP ViT-H/14.

## Ta mission maintenant (dans l'ordre)

**A. Préparer THINGS-EEG2 une seule fois pour tout le monde.**
- Données : [OSF](https://osf.io/3jk45/), 10 personnes, 63 électrodes. Entraînement : 16 540 images vues 4 fois. Test : 200 images vues 80 fois.
- Préparation de NeuroPlato (papier, section 4.2) : couper les enregistrements bruts de −0,2 à 1,0 s autour de l'apparition de l'image, à 250 Hz ; corriger la ligne de base avant l'image ; garder la fenêtre 0–1 s (250 échantillons) ; puis **blanchir les canaux séparément pour chaque séance**, avec la covariance des échantillons post-image d'entraînement de cette séance, sans les étiquettes. Ce blanchiment fait partie de la méthode : la carte de sujet fournie a `alignment=None`, il faut donc le calculer.
- Il faut donc aussi les enregistrements d'entraînement, pas seulement ceux du test. Vérifie la place avant de télécharger, et propose à Reda le plan de téléchargement.

**B. Test complet de NeuroPlato.** Les 200 images × les 10 personnes, à 1, 4 et 80 vues, plus le contrôle anti-triche. Compare aux chiffres annoncés (96,3 % à 80 vues, 34,0 % à 1 vue, 25,9 % sur une personne jamais vue).

**C. Adapter REVE et Meta (UBM) sur la même tâche, avec la même séparation train/test.**
- Le plus simple d'abord : modèle figé + petite sortie greffée (« attentive pooling » puis projection), entraînée avec une perte contrastive vers la description des images.
- Ensuite : réentraîner les dernières couches ou ajouter des LoRA.
- Enfin, si c'est utile : réentraînement complet.
- Cible : l'espace OpenCLIP ViT-H/14 (le même que NeuroPlato, pratique pour la suite), et DINOv2-large si NeuralBench le fait déjà.
- Exemple Meta : `pip install neuralbench`, puis `neuralbench eeg lite -m universal_brain_eeg -w frozen_no-agg_attentive lpft_no-agg_attentive`.

**D. Tableau final.** Modèle | bonne image 1re à 1 vue | dans les 5 premières | personne jamais vue | contrôle anti-triche. On garde le meilleur **parmi ceux qu'on peut modifier** (REVE ou Meta) pour la suite, et NeuroPlato reste le score à battre.

**Ensuite (ne commence pas sans l'accord de Reda) :** faire tourner Evoke-Turbo tel quel sur une H200, puis le brancher au cerveau par le texte, puis entraîner un petit module (démarré à zéro, comme la branche caméra de WorldCrafter) qui lui donne directement la description.

## Règles de rigueur (toujours)

1. **Contrôle anti-triche à chaque test** : on associe les signaux aux mauvaises images, et le score doit retomber au hasard. Sinon, il y a une fuite ou un bug. (Précédent connu : un jeu de données EEG de 2017 où les modèles reconnaissaient le moment d'enregistrement, pas l'image.)
2. **Même séparation train/test pour tous les modèles**, et on ne regarde jamais le test pour régler quoi que ce soit.
3. **Le score à 1 vue est le vrai score** du projet (en direct, on ne voit qu'une fois). Les scores à 80 vues servent seulement de vérification.
4. Pour chaque chiffre, dis d'où il vient : mesuré par nous, ou annoncé par les auteurs.
5. Licences : vérifie le fichier de licence avant d'utiliser un nouveau modèle (les licences Tencent excluent souvent l'UE).

## Les notes de recherche

- `docs/recherche/modeles_cerveau_recents.md` : modèles cerveau, scores publiés, Meta, rêves, casques.
- `docs/recherche/world_models_recents.md` : comparaison des world models de fin 2026, licences, comment brancher une description.
- `docs/recherche/` (autres fichiers) : Tesla Reality View, World Labs Atlas, world models de conduite et temps réel, faisabilité.
- `docs/rapport-world-models-temps-reel.md` : le rapport de départ (Tesla Reality View et équivalents open source).
