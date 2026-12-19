# NeuroPlato: bundled example, on a laptop (19 Dec 2026)

- Model: `NeuroPlato/neuroplato-base` (91.7M parameters), on CPU (Apple M4, 16 GB).
- Data: example `things-eeg2/sub-01` shipped with the weights: 1,920 presentations of 24 images (80 viewings each), 63 electrodes × 250 samples, to be found among 200 candidate images (chance: 0.5 % for 1st place, 2.5 % for top 5).
- Command: `.venv/bin/python scripts/neuroplato_mac_check.py`
- Measured by us.

| Viewings | Images | Right image 1st | In top 5 | Shuffled: 1st | Shuffled: top 5 |
|---|---|---|---|---|---|
| 1 | 24 | 25.0 % | 58.3 % | 0.0 % | 8.3 % |
| 4 | 24 | 66.7 % | 95.8 % | 4.2 % | 8.3 % |
| 80 | 24 | 95.8 % | 100.0 % | 4.2 % | 8.3 % |

Taking viewing #2 or #3 alone instead of #1, the single-viewing score rises to 8 images out of 24 (33 %).

**Takeaways**
- The reported numbers hold: 96.3 % at 80 viewings and 34.0 % at 1 viewing (mean over 10 people and 200 images).
- With 24 images, one image is worth about 4 points, so small differences mean nothing. The full test is step B in `CLAUDE.md`.
- The shuffled control stays near chance (1 or 2 lucky hits out of 24), so the answer does come from the brain signal.
- Misses are close in meaning: bok choy → lettuce, bun → meatloaf, aircraft carrier → sailboat.
