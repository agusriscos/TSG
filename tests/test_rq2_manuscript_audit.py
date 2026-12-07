"""Lock the RQ2 manuscript to the BROJA control tables."""

from __future__ import annotations

import csv
import json
import re
from decimal import Decimal, ROUND_HALF_EVEN
from pathlib import Path

from tsg.audit.rq2_broja_controls import plug_in_synergy_bias_bits

_ROOT = Path("paper/latex")
_TABLES = Path("outputs/reports/rq2_broja_controls/tables")
_HIGHLIGHT_TWO = (
    "Families carry unique information, yet compact pairs dominate the Pareto frontier."
)
_RETRACTED = (
    "especially in one-versus-rest configurations",
    "Sparse one-versus-rest",
    "strong synergy in chaotic flows and nonstationary",
    "pronounced synergy in chaotic flows and nonstationary",
    "overwhelmingly synergistic",
    "shift decisively toward synergy",
    "sparse layouts (one-versus-rest",
)


def _load(name: str) -> list[dict[str, str]]:
    with (_TABLES / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _half_even(value: float, digits: int = 3) -> str:
    quantum = Decimal("1").scaleb(-digits)
    decimal_value = Decimal(format(float(value), "f"))
    return format(decimal_value.quantize(quantum, rounding=ROUND_HALF_EVEN), "f")


def _sources() -> str:
    parts = [
        (_ROOT / "main.tex").read_text(encoding="utf-8"),
        (_ROOT / "supplementary.tex").read_text(encoding="utf-8"),
    ]
    parts.extend(path.read_text(encoding="utf-8") for path in (_ROOT / "sections").glob("*.tex"))
    return "\n".join(parts)


def _row(rows: list[dict[str, str]], **query: str) -> dict[str, str]:
    matches = [row for row in rows if all(row[key] == value for key, value in query.items())]
    assert len(matches) == 1, query
    return matches[0]


def _highlights(source: str) -> list[str]:
    block = source.split(r"\begin{highlights}")[-1].split(r"\end{highlights}")[0]
    return [item.strip() for item in re.findall(r"\\item (.+)", block)]


def test_highlight_two_stays_inside_the_elsevier_limit() -> None:
    main = (_ROOT / "main.tex").read_text(encoding="utf-8")
    standalone = (_ROOT / "highlights.tex").read_text(encoding="utf-8")
    assert _highlights(main) == _highlights(standalone)
    assert _highlights(main)[1] == _HIGHLIGHT_TWO
    assert len(_HIGHLIGHT_TWO) <= 85


def test_retracted_synergy_wording_is_gone_and_table_s4_numbers_remain() -> None:
    source = _sources()
    for phrase in _RETRACTED:
        assert phrase not in source
    supplementary = (_ROOT / "supplementary.tex").read_text(encoding="utf-8")
    assert "1.945" in supplementary
    assert "1.827" in supplementary
    assert "0.132" in supplementary
    assert r"3\times 3\times 12=108" in supplementary
    assert r"\label{tab:S10}" in supplementary
    assert r"\label{fig:S12}" in supplementary
    assert (_ROOT / "figures" / "Figure_S12.pdf").is_file()


def test_reproduction_lock_and_atom_identity() -> None:
    lock = _load("reproduction_lock.csv")
    errors = [abs(float(row["abs_error"])) for row in lock]
    assert errors
    assert max(errors) <= 1e-3
    summary = _load("broja_permutation_summary.csv")
    worst = 0.0
    keys = ("replica", "scope", "group", "family_i", "family_j")
    grouped: dict[tuple[str, ...], dict[str, float]] = {}
    for row in summary:
        if row["atom"] == "synergy_fraction":
            continue
        grouped.setdefault(tuple(row[key] for key in keys), {})[row["atom"]] = float(row["a_obs"])
    for atoms in grouped.values():
        total = atoms["redundancy"] + atoms["unique_i"] + atoms["unique_j"] + atoms["synergy"]
        worst = max(worst, abs(total - atoms["mi_joint"]))
    assert worst < 1e-6
    for row in summary:
        if row["atom"] == "synergy_fraction":
            continue
        excess = float(row["a_obs"]) - float(row["a_null_mean"])
        assert abs(excess - float(row["delta"])) < 1e-6


def test_cited_control_numbers_match_the_tables() -> None:
    summary = _load("broja_permutation_summary.csv")
    source = _sources()
    structured = [
        row for row in summary
        if row["group"] == "structured_other" and row["atom"] == "synergy"
    ]
    r20 = [row for row in structured if row["replica"] == "R20"]
    r60 = [row for row in structured if row["replica"] == "R60"]
    assert _half_even(min(float(row["a_null_mean"]) for row in r20)) == "0.117"
    assert _half_even(max(float(row["a_null_mean"]) for row in r20)) == "0.126"
    assert _half_even(min(float(row["a_obs"]) for row in r60)) == "0.014"
    assert _half_even(max(float(row["a_obs"]) for row in r60)) == "0.065"
    assert "0.117" in source and "0.126" in source
    assert "0.014" in source and "0.065" in source
    fractions = [
        row for row in summary
        if row["group"] == "structured_other" and row["replica"] == "R20" and row["atom"] == "synergy_fraction"
    ]
    assert _half_even(min(float(row["a_null_mean"]) for row in fractions), 2) == "0.66"
    assert _half_even(max(float(row["a_null_mean"]) for row in fractions), 2) == "0.69"

    unique = _row(
        summary,
        replica="R20",
        scope="global",
        family_i="visibility",
        family_j="transition",
        atom="unique_j",
    )
    assert _half_even(float(unique["a_obs"])) == "0.119"
    assert _half_even(float(unique["a_null_mean"])) == "0.029"
    assert _half_even(float(unique["p_holm"])) == "0.012"
    minimum = _row(
        summary,
        replica="R20",
        scope="global",
        family_i="visibility",
        family_j="transition",
        atom="unique_min",
    )
    assert _half_even(float(minimum["a_null_mean"])) == "0.022"
    section = (_ROOT / "sections" / "04_results.tex").read_text(encoding="utf-8")
    assert r"null mean $0.029$ for that individual atom" in section
    assert r"$0.022$ for the pair minimum in Table~S10, Panel~A" in section
    assert r"correlated ARMA also passes Holm ($\Omega=+0.213$" in section

    chaotic = _row(
        summary,
        replica="R20",
        group="chaotic_flows",
        family_i="proximity",
        family_j="similarity",
        atom="synergy",
    )
    joint = _row(
        summary,
        replica="R20",
        group="chaotic_flows",
        family_i="proximity",
        family_j="similarity",
        atom="mi_joint",
    )
    assert _half_even(float(chaotic["a_obs"])) == "0.372"
    assert _half_even(float(joint["a_obs"])) == "0.812"
    assert _half_even(float(chaotic["a_null_mean"])) == "0.119"
    assert _half_even(float(chaotic["p_holm"])) == "0.036"
    later = _row(
        summary,
        replica="R60",
        group="chaotic_flows",
        family_i="proximity",
        family_j="similarity",
        atom="synergy",
    )
    later_joint = _row(
        summary,
        replica="R60",
        group="chaotic_flows",
        family_i="proximity",
        family_j="similarity",
        atom="mi_joint",
    )
    assert _half_even(float(later["a_obs"])) == "0.180"
    assert _half_even(float(later_joint["a_obs"])) == "0.791"
    assert _half_even(float(later["a_null_mean"])) == "0.034"
    assert _half_even(float(later["p_holm"])) == "0.012"
    for token in ("0.372", "0.812", "0.180", "0.791", "0.036"):
        assert token in source

    bias = plug_in_synergy_bias_bits(40)
    assert abs(bias - 0.07213475204444818) < 1e-12
    assert "0.072" in source


def test_synergy_decision_uses_bits_at_both_sample_sizes() -> None:
    summary = _load("broja_permutation_summary.csv")
    decision = json.loads((_TABLES / "decision.json").read_text(encoding="utf-8"))

    def passes(replica: str, group: str, left: str, right: str, atom: str) -> bool:
        row = _row(summary, replica=replica, group=group, family_i=left, family_j=right, atom=atom)
        return float(row["a_obs"]) > float(row["a_null_q95"]) and float(row["p_holm"]) < 0.05

    survivors = []
    for group in ("stochastic", "chaotic_flows", "discrete_maps", "structured_other"):
        pairs = {
            (row["family_i"], row["family_j"])
            for row in summary
            if row["group"] == group and row["replica"] == "R20"
        }
        for left, right in pairs:
            both = all(
                passes(replica, group, left, right, atom)
                for replica in ("R20", "R60")
                for atom in ("mi_joint", "synergy")
            )
            if both:
                survivors.append((group, left, right))
    assert survivors == [("chaotic_flows", "proximity", "similarity")]
    recorded = [
        (item["group"], item["family_i"], item["family_j"])
        for item in decision["decisions"]
        if item["survives_both"]
    ]
    assert recorded == survivors


def test_omega_r60_footnote_matches_the_regime_table() -> None:
    omega = _load("omega_r60.csv")
    source = (_ROOT / "supplementary.tex").read_text(encoding="utf-8")
    focus = {
        "fbm_antipersistent": ("0.370", "0.017"),
        "fbm_persistent": ("-0.011", "0.764"),
        "rossler": ("-0.008", "0.923"),
        "arma_correlated": ("0.213", "0.017"),
        "logistic_weak": ("0.060", "0.017"),
        "regime_switching": ("-0.050", "0.017"),
    }
    for group, (point, probability) in focus.items():
        row = _row(omega, mode="A", scope="regime", group=group)
        assert _half_even(float(row["omega"])) == point
        assert _half_even(float(row["p_holm"])) == probability
        assert point in source
        assert probability in source
    arma = _row(omega, mode="A", scope="regime", group="arma_correlated")
    assert float(arma["ci_low"]) > 0.0
    weak = _row(omega, mode="A", scope="regime", group="logistic_weak")
    switching = _row(omega, mode="A", scope="regime", group="regime_switching")
    assert float(weak["ci_low"]) < 0.0 < float(weak["ci_high"])
    assert float(switching["ci_low"]) < 0.0 < float(switching["ci_high"])
    global_row = _row(omega, mode="A", scope="global", group="global")
    assert _half_even(float(global_row["omega"])) == "0.401"
    assert _half_even(float(global_row["ci_low"])) == "0.322"
    assert _half_even(float(global_row["ci_high"])) == "0.490"
    discrete = _row(omega, mode="A", scope="group", group="discrete_maps")
    assert _half_even(float(discrete["omega"])) == "-0.025"
    structured = _row(omega, mode="B", scope="group", group="structured_other")
    assert _half_even(float(structured["omega"])) == "0.221"
    assert _half_even(float(structured["ci_low"])) == "0.054"
    assert _half_even(float(structured["ci_high"])) == "0.436"


def test_table_s10_cells_match_the_control_csv() -> None:
    summary = _load("broja_permutation_summary.csv")
    supplementary = (_ROOT / "supplementary.tex").read_text(encoding="utf-8")
    names = {
        "visibility": "Visibility",
        "proximity": "Proximity",
        "transition": "Transition",
        "similarity": "Similarity",
    }
    pairs = (
        ("visibility", "proximity"),
        ("visibility", "transition"),
        ("visibility", "similarity"),
        ("proximity", "transition"),
        ("proximity", "similarity"),
        ("transition", "similarity"),
    )
    for left, right in pairs:
        cells = []
        for replica, atom in (("R20", "unique_min"), ("R60", "unique_min")):
            row = _row(summary, replica=replica, scope="global", family_i=left, family_j=right, atom=atom)
            observed = float(row["a_obs"])
            null = float(row["a_null_mean"])
            cells.extend(
                [_half_even(observed), _half_even(null), _half_even(observed - null)]
            )
        holm = _row(summary, replica="R20", scope="global", family_i=left, family_j=right, atom="unique_min")
        cells.insert(3, _half_even(float(holm["p_holm"])))
        for replica in ("R20", "R60"):
            row = _row(summary, replica=replica, scope="global", family_i=left, family_j=right, atom="mi_joint")
            cells.extend([_half_even(float(row["a_obs"])), _half_even(float(row["a_null_mean"]))])
        line = f"{names[left]}--{names[right]} & " + " & ".join(cells)
        assert line in supplementary
    state = json.loads((_TABLES / "decision.json").read_text(encoding="utf-8"))
    visibility = next(row for row in state["state27"]["families"] if row["family"] == "visibility")
    assert _half_even(float(visibility["i_obs"])) == "2.530"
    assert _half_even(float(visibility["i_null_mean_b500"])) == "0.864"
    assert state["solver"]["n_calls"] == 34068
    assert state["solver"]["n_failures"] == 0
    assert state["solver"]["n_not_converged"] == 0
    assert state["solver"]["n_guard_lifted"] == 20
    assert "34068" in supplementary
    assert "2.530" in supplementary
