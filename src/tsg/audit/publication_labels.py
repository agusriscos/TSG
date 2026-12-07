"""Publication labels for regimes, TS2G families, methods, and descriptors.

The maps follow the manuscript catalog: Table 1 (regime names and row order),
Table 2 (family and method names), and Table 3 (short descriptor symbols).
Code identifiers stay unchanged in configs, feature columns, and seeds. Axis
text and captions should pass through these maps so later figures (main-text
Figs. 1--8 and supplementary Figs. S1--S6) share one vocabulary.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

# Table 1, Panel A, top to bottom.
REGIME_PUBLICATION_ORDER: tuple[str, ...] = (
    "white_noise",
    "fbm_antipersistent",
    "brownian",
    "fbm_persistent",
    "arma_correlated",
    "quasiperiodic",
    "lorenz",
    "rossler",
    "henon",
    "logistic_weak",
    "logistic",
    "regime_switching",
)

REGIME_PUBLICATION_LABELS: dict[str, str] = {
    "white_noise": "White noise",
    "fbm_antipersistent": "Antipersistent fBm",
    "brownian": "Brownian motion",
    "fbm_persistent": "Persistent fBm",
    "arma_correlated": "Correlated ARMA",
    "quasiperiodic": "Quasiperiodic",
    "lorenz": "Lorenz flow",
    "rossler": "Rössler flow",
    "henon": "Hénon map",
    "logistic_weak": "Weak logistic map",
    "logistic": "Full logistic map",
    "regime_switching": "Regime switching",
}

# Grouped heatmap order: Visibility, Proximity, Transition, Similarity.
FAMILY_PUBLICATION_ORDER: tuple[str, ...] = (
    "visibility",
    "proximity",
    "transition",
    "similarity",
)

FAMILY_PUBLICATION_LABELS: dict[str, str] = {
    "visibility": "Visibility",
    "proximity": "Proximity",
    "transition": "Transition",
    "similarity": "Similarity",
}

FAMILY_BASE_METHODS: dict[str, tuple[str, ...]] = {
    "visibility": ("NVG", "HVG"),
    "proximity": ("RN", "kNN"),
    "transition": ("STN", "OPN"),
    "similarity": ("Correlation", "Segment"),
}

METHOD_PUBLICATION_ORDER: tuple[str, ...] = tuple(
    method
    for family in FAMILY_PUBLICATION_ORDER
    for method in FAMILY_BASE_METHODS[family]
)

METHOD_PUBLICATION_LABELS: dict[str, str] = {
    "NVG": "NVG",
    "HVG": "HVG",
    "RN": "RN",
    "kNN": "kNN",
    "STN": "STN",
    "OPN": "OPN",
    "Correlation": "Correlation",
    "Segment": "Segment",
    "dHVG": "dHVG",
}

# Short symbols consistent with Table 3, in that table's row order.
DESCRIPTOR_PUBLICATION_SYMBOLS: dict[str, str] = {
    "comp": "Nc",
    "lcc": "sLCC",
    "c_avg": "C",
    "e_glob": "Eglob",
    "assortativity_r": "rk",
    "cv_k": "CVk",
    "h_pk": "Hk",
    "skew_k": "γk",
    "l_lcc": "LLCC",
    "d_lcc": "DLCC",
    "lambda2_g": "λ2",
    "lambda2_lcc": "λ2(LCC)",
    "lambda2_tilde": "λ̃2",
    "lambda_max": "λmax",
    "i_dir": "Idir",
    "self_loop_ratio": "ρself",
}

DESCRIPTOR_PUBLICATION_ORDER: tuple[str, ...] = tuple(DESCRIPTOR_PUBLICATION_SYMBOLS)

# Matplotlib mathtext for the same Table 3 symbols (bars and subscripts).
DESCRIPTOR_MATHTEXT: dict[str, str] = {
    "comp": r"N_{c}",
    "lcc": r"s_{\mathrm{LCC}}",
    "c_avg": r"\bar{C}",
    "e_glob": r"E_{\mathrm{glob}}",
    "assortativity_r": r"r_{k}",
    "cv_k": r"\mathrm{CV}_{k}",
    "h_pk": r"H_{k}",
    "skew_k": r"\gamma_{k}",
    "l_lcc": r"L_{\mathrm{LCC}}",
    "d_lcc": r"D_{\mathrm{LCC}}",
    "lambda2_g": r"\lambda_{2}",
    "lambda2_lcc": r"\lambda_{2}(\mathrm{LCC})",
    "lambda2_tilde": r"\tilde{\lambda}_{2}",
    "lambda_max": r"\lambda_{\max}",
    "i_dir": r"I_{\mathrm{dir}}",
    "self_loop_ratio": r"\rho_{\mathrm{self}}",
}


def regime_label(regime_id: str) -> str:
    """Return the Table 1 name of ``regime_id``, or the id if it is unknown."""
    return REGIME_PUBLICATION_LABELS.get(str(regime_id), str(regime_id))


def family_label(family_id: str) -> str:
    """Return the Table 2 family name of ``family_id``."""
    return FAMILY_PUBLICATION_LABELS.get(str(family_id), str(family_id))


def method_label(method_id: str) -> str:
    """Return the publication name of a TS2G method id."""
    return METHOD_PUBLICATION_LABELS.get(str(method_id), str(method_id))


def descriptor_symbol(descriptor_id: str) -> str:
    """Return the Table 3 short symbol of a descriptor id."""
    return DESCRIPTOR_PUBLICATION_SYMBOLS.get(str(descriptor_id), str(descriptor_id))


def descriptor_mathtext(descriptor_id: str) -> str:
    """Return the Table 3 symbol as Matplotlib mathtext, without delimiters."""
    key = str(descriptor_id)
    if key in DESCRIPTOR_MATHTEXT:
        return DESCRIPTOR_MATHTEXT[key]
    return descriptor_symbol(key)


def feature_axis_label(feature_id: str) -> str:
    """Format ``{family}__{method}__{descriptor}`` as ``method`` + Table 3 symbol.

    The family is omitted because marker or bar color carries it. Examples:
    ``visibility__NVG__c_avg`` → ``$\\mathrm{NVG}\\,\\bar{C}$``,
    ``visibility__NVG__assortativity_r`` → ``$\\mathrm{NVG}\\,r_{k}$``,
    ``proximity__RN__c_avg`` → ``$\\mathrm{RN}\\,\\bar{C}$``.

    Parameters
    ----------
    feature_id
        Column name from the sanitized descriptor matrix.

    Returns
    -------
    str
        A single mathtext string. Unknown columns are returned unchanged.
    """
    parts = str(feature_id).split("__")
    if len(parts) < 3:
        return str(feature_id)
    method = method_label(parts[1])
    symbol = descriptor_mathtext(parts[2])
    return rf"$\mathrm{{{method}}}\,{symbol}$"


def pair_axis_label(pair_id: str) -> str:
    """Two-line Table 1 label for a ``regime_a__regime_b`` frontier id."""
    left, right = str(pair_id).split("__", 1)
    return f"{regime_label(left)}\nvs {regime_label(right)}"


def ordered_feature_names(columns: Iterable[str]) -> list[str]:
    """Order feature columns by family, method, then Table 3 descriptor.

    Parameters
    ----------
    columns
        Names of the form ``{family}__{method}__{descriptor}``. Columns that
        do not belong to the eight base methods are appended, in their
        original order, so a caller never loses an active feature.

    Returns
    -------
    list[str]
        ``columns`` rearranged. The length equals the number of unique names.
    """
    available = set(columns)
    ordered: list[str] = []
    for family in FAMILY_PUBLICATION_ORDER:
        for method in FAMILY_BASE_METHODS[family]:
            for desc in DESCRIPTOR_PUBLICATION_ORDER:
                name = f"{family}__{method}__{desc}"
                if name in available:
                    ordered.append(name)
    seen = set(ordered)
    ordered.extend(name for name in columns if name not in seen)
    return ordered


def feature_blocks(
    columns: Sequence[str],
) -> list[tuple[str, str, int, int]]:
    """Return ``(family, method, start, end)`` spans over ``columns``.

    ``end`` is exclusive. A span breaks whenever the family or the method
    changes, which matches a matrix already passed through
    :func:`ordered_feature_names`.
    """
    blocks: list[tuple[str, str, int, int]] = []
    if len(columns) == 0:
        return blocks
    start = 0
    family, method = _split_feature(columns[0])
    for index, name in enumerate(columns[1:], start=1):
        next_family, next_method = _split_feature(name)
        if next_family != family or next_method != method:
            blocks.append((family, method, start, index))
            family, method, start = next_family, next_method, index
    blocks.append((family, method, start, len(columns)))
    return blocks


def _split_feature(name: str) -> tuple[str, str]:
    parts = str(name).split("__")
    if len(parts) >= 3:
        return parts[0], parts[1]
    if len(parts) == 2:
        return parts[0], parts[1]
    return "", str(name)
