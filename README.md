# TSG — celda de evaluación N=1500 / SNR=20 dB

El manuscrito usa el árbol `outputs/n1500_snr20_bundle/`. Lo genera:

```bash
uv venv .venv
uv pip install -e ".[dev]"
source .venv/bin/activate
python scripts/export_n1500_snr20_bundle.py
```

Ese script reconstruye los cinco bloques sobre la celda fija N=1500 / SNR=20 dB (series largas bajo ruido observacional; no es un operating point del protocolo de dificultad):

- B3 fronteras difíciles, a partir de la curva y la caché en `outputs/reports/phase2_hard_frontiers/`
- B1 información (PID, O-información, Shapley, Pareto) sobre los mismos registros
- B2 subrogados (Shuffled / FT / IAAFT) con SNR=20 dB observacional
- B4 invarianzas sobre series limpias de N=1500
- B5 mapas de fase en la rejilla reducida que incluye esa celda

Las figuras y tablas planas quedan en `outputs/n1500_snr20_bundle/paper_bundle/`.

Los CLI de cada bloque (`scripts/run_phase1_audit.py`, `run_information_audit.py`, `run_surrogate_audit.py`, `run_invariance_audit.py`, `run_phase_maps_audit.py`) siguen disponibles. La configuración del panel está en `configs/phase2_*.yaml`. La suite de regímenes es `configs/synthetic_suite_phase1.yaml`.

## Tests

```bash
pytest
```
