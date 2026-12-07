# N=1500 / SNR=20 dB evaluation cell

Separate output tree for the fixed evaluation cell **N=1500**, **SNR=20 dB**
(long series under observational noise; not a difficulty-protocol operating point).

Generated (UTC): `2026-11-26T06:47:38Z`

## Layout

- `meta/evaluation_cell.json` — fixed evaluation-cell metadata (metrics from the B3 difficulty curve)
- `reports/phase2_hard_frontiers/` — B3 panel + difficulty slice for this cell
- `reports/phase2_information/` — B1 on the same SNR=20 records
- `reports/phase2_information_advanced/` — BROJA PID, Ω bootstrap (B=1000, 1000 permutations) and SII on the B1 features. No stress suite.
- `reports/phase2_phase_maps/` — B5 light landscape N=[500, 1000, 1500] × SNR=['inf', 20.0, 10.0, 0.0]
- `reports/phase2_surrogates/` — B2 at N=1500 with observational SNR=20
- `reports/phase2_invariance/` — B4 at N=1500 **clean** (controlled transforms)
- `paper_bundle/` — flat PNG + CSV copies with `b*_` prefixes

## Notes

- Difficulty-cell ensembles use R=20 (not the clean-panel R=30).
- B2 applies SNR=20 dB to originals before Shuffled/FT/IAAFT (same R).
- B4 keeps clean originals at N=1500 so `snr_10` remains a controlled probe.
- B5 keeps all paper regimes; grid is coarsened vs the full N×SNR sweep but includes this cell.
- The advanced information report reuses the B1 panel of this cell (N=1500, SNR=20 dB, R=20, 240 series). Flat copies use the `b1_` prefix. Generated (UTC): `2026-11-26T09:23:15Z`.
