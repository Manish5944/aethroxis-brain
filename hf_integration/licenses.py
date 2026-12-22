"""License analysis for Hugging Face models and datasets.

Public accessibility on the Hub does NOT mean unrestricted use. This module
extracts license identifiers from Hub metadata/cards and produces a cautious,
structured assessment. It is engineering guidance, not legal advice, and
never pretends an unknown/custom license is permissive.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

_DISCLAIMER = (
    "Automated engineering assessment only, not legal advice. Review the "
    "license text and any gated/acceptable-use terms before use."
)

_PERMISSIVE = {
    "apache-2.0": "Apache License 2.0",
    "mit": "MIT License",
    "bsd-2-clause": "BSD 2-Clause",
    "bsd-3-clause": "BSD 3-Clause",
    "isc": "ISC License",
    "unlicense": "The Unlicense",
    "cc0-1.0": "CC0 1.0 Public Domain",
    "zlib": "zlib License",
    "bsl-1.0": "Boost Software License 1.0",
    "postgresql": "PostgreSQL License",
    "python-2.0": "Python License 2.0",
    "wtfpl": "WTFPL",
    "artistic-2.0": "Artistic License 2.0",
    "ecl-2.0": "Educational Community License 2.0",
}
_ATTRIBUTION = {
    "cc-by-4.0": "Creative Commons Attribution 4.0",
    "cc-by-3.0": "Creative Commons Attribution 3.0",
    "cc-by-2.0": "Creative Commons Attribution 2.0",
    "cc-by-sa-4.0": "Creative Commons Attribution-ShareAlike 4.0",
    "cc-by-sa-3.0": "Creative Commons Attribution-ShareAlike 3.0",
    "openrail": "OpenRAIL (use-based restrictions)",
    "creativeml-openrail-m": "CreativeML OpenRAIL-M (use-based restrictions)",
    "bigscience-openrail-m": "BigScience OpenRAIL-M (use-based restrictions)",
    "bigcode-openrail-m": "BigCode OpenRAIL-M (use-based restrictions)",
    "openrail++": "OpenRAIL++ (use-based restrictions)",
}
_NON_COMMERCIAL_PREFIXES = ("cc-by-nc", "cc-by-nc-sa", "cc-by-nc-nd", "non-commercial", "noncommercial")
_COPYLEFT_PREFIXES = ("gpl", "agpl", "lgpl", "eupl", "mpl-2.0", "cddl", "epl")
_CUSTOM_PREFIXES = ("llama", "gemma", "mistral-research", "qwen-research", "deepseek", "baichuan", "yi", "internlm", "falcon", "mpt", "tinylama", "apple-amlr", "ms-pl")


def normalize_license(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple, set)):
        parts = [normalize_license(v) for v in value]
        parts = [p for p in parts if p]
        return ", ".join(dict.fromkeys(parts))
    text = str(value).strip().lower()
    if not text:
        return ""
    text = text.replace("_", "-").replace(" ", "-")
    for prefix in ("license:",):
        if text.startswith(prefix):
            text = text[len(prefix):]
    aliases = {
        "apache2": "apache-2.0",
        "apache-2": "apache-2.0",
        "apache": "apache-2.0",
        "cc-by-4": "cc-by-4.0",
        "cc-by-sa-4": "cc-by-sa-4.0",
        "cc-by-nc-4.0": "cc-by-nc-4.0",
        "cc-by-nc-sa-4.0": "cc-by-nc-sa-4.0",
        "gpl-3": "gpl-3.0",
        "gpl-3.0-only": "gpl-3.0",
        "agpl-3.0-only": "agpl-3.0",
        "other": "other",
        "unknown": "unknown",
        "none": "",
    }
    return aliases.get(text, text)


def license_ids_from_tags(tags: Iterable[Any]) -> List[str]:
    out: List[str] = []
    for tag in tags or []:
        text = str(tag or "").strip()
        if text.lower().startswith("license:"):
            norm = normalize_license(text.split(":", 1)[1])
            if norm and norm not in out:
                out.append(norm)
    return out


def analyze_license(
    license_value: Any,
    *,
    gated: Any = None,
    extra_gated_prompt: Optional[str] = None,
    kind: str = "model",
    use_case: str = "general",
    source: str = "hub_metadata",
) -> Dict[str, Any]:
    """Return a structured, cautious license assessment.

    ``license_value`` may be a single id, a list of ids, or a comma separated
    string (as returned in several card metadata variants).
    """
    raw = license_value
    norm = normalize_license(license_value)
    ids = [p.strip() for p in norm.split(",") if p.strip()]
    gated_value = gated if gated not in (None, "", False, "false", "False") else False
    requires_acceptance = bool(gated_value)
    warnings: List[str] = []
    obligations: List[str] = []
    notes: List[str] = []

    def _result(
        *,
        known: bool,
        category: str,
        commercial_use: str,
        fine_tuning_allowed: str,
        risk: str,
        name: Optional[str] = None,
        extra_warnings: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        all_warnings = list(warnings) + list(extra_warnings or [])
        if requires_acceptance:
            all_warnings.append(
                "Repository is gated: access requires accepting the repository terms "
                "and an authorized HF token."
            )
        if kind == "dataset":
            all_warnings.append(
                "Public dataset access does not grant unrestricted use; verify the "
                "dataset card, license terms and any subject/privacy restrictions."
            )
            if extra_gated_prompt:
                all_warnings.append("Dataset has additional gated-access conditions.")
        all_warnings.append("Public access is not the same as an unrestricted license.")
        return {
            "ok": True,
            "license": raw if isinstance(raw, (str, type(None))) else ids,
            "normalized": ids,
            "known": known,
            "name": name,
            "category": category,
            "commercial_use": commercial_use,
            "fine_tuning_allowed": fine_tuning_allowed,
            "allowed_for_rag": "yes" if category in (
                "permissive", "attribution", "share_alike", "copyleft"
            ) else ("conditional" if category in ("non_commercial", "custom", "unknown") else "unknown"),
            "allowed_for_evaluation": "yes" if category in (
                "permissive", "attribution", "share_alike", "copyleft"
            ) else "conditional",
            "redistribution_obligations": obligations,
            "risk": risk,
            "gated": bool(requires_acceptance),
            "gated_value": gated if gated is not None else False,
            "requires_acceptance": requires_acceptance,
            "use_case": use_case,
            "warnings": list(dict.fromkeys(all_warnings)),
            "notes": notes,
            "source": source,
            "disclaimer": _DISCLAIMER,
        }

    if not ids:
        return _result(
            known=False, category="unknown", commercial_use="unclear",
            fine_tuning_allowed="unknown", risk="high",
            extra_warnings=["No license could be determined from Hub metadata/card."],
        )

    if len(ids) > 1:
        warnings.append("Multiple licenses/tags detected: " + ", ".join(ids))

    # Evaluate each identifier, keep the most restrictive result category.
    assessments: List[Dict[str, Any]] = []
    for lid in ids:
        if lid in _PERMISSIVE:
            assessments.append({
                "known": True, "category": "permissive",
                "commercial_use": "allowed", "fine_tuning_allowed": "yes",
                "risk": "low", "name": _PERMISSIVE[lid], "obligations": [
                    "Preserve copyright and license notices" if lid != "cc0-1.0" and lid != "unlicense" else "No attribution required",
                ], "warnings": [],
            })
        elif lid in _ATTRIBUTION:
            share_alike = "sa" in lid or "openrail" in lid
            restrictions = "openrail" in lid
            assessments.append({
                "known": True,
                "category": "share_alike" if share_alike else "attribution",
                "commercial_use": "allowed_with_restrictions" if restrictions else "allowed_with_attribution",
                "fine_tuning_allowed": "conditional" if restrictions else "yes",
                "risk": "medium",
                "name": _ATTRIBUTION[lid],
                "obligations": (
                    ["Attribute the source and keep share-alike terms for derivatives"]
                    if share_alike and not restrictions else
                    ["Provide attribution to the original creator"]
                    + (["Comply with OpenRAIL use-based restrictions (no unlawful/harmful use)"] if restrictions else [])
                ),
                "warnings": ["Use-based restrictions apply; review the full license text."] if restrictions else [],
            })
        elif lid.startswith(_NON_COMMERCIAL_PREFIXES):
            assessments.append({
                "known": True, "category": "non_commercial",
                "commercial_use": "not_allowed", "fine_tuning_allowed": "conditional",
                "risk": "high",
                "name": lid.upper(),
                "obligations": ["Non-commercial use only; attribution/share-alike may apply"],
                "warnings": ["Non-commercial license: commercial use and some training uses are restricted."],
            })
        elif lid.startswith(_COPYLEFT_PREFIXES):
            assessments.append({
                "known": True, "category": "copyleft",
                "commercial_use": "allowed_with_obligations", "fine_tuning_allowed": "conditional",
                "risk": "medium",
                "name": lid.upper(),
                "obligations": ["Copyleft/source-availability obligations may apply to derivatives"],
                "warnings": ["Copyleft obligations can affect distribution of derivative models/data."],
            })
        elif lid.startswith(_CUSTOM_PREFIXES) or lid in ("custom", "other-custom"):
            assessments.append({
                "known": True, "category": "custom",
                "commercial_use": "conditional", "fine_tuning_allowed": "conditional",
                "risk": "high",
                "name": lid,
                "obligations": ["Custom community license terms apply (acceptable-use, attribution, thresholds)"],
                "warnings": ["Custom/community license: read the specific terms before commercial use or training."],
            })
        elif lid in ("other", "unknown", "unlicensed", "proprietary"):
            assessments.append({
                "known": False, "category": "unknown",
                "commercial_use": "unclear", "fine_tuning_allowed": "unknown",
                "risk": "high", "name": lid,
                "obligations": [], "warnings": [f"License marked '{lid}': terms are not determinable from the id alone."],
            })
        else:
            assessments.append({
                "known": False, "category": "unknown",
                "commercial_use": "unclear", "fine_tuning_allowed": "unknown",
                "risk": "high", "name": lid,
                "obligations": [], "warnings": [f"Unrecognized license identifier '{lid}': manual review required."],
            })

    rank = {"low": 0, "medium": 1, "high": 2, "unknown": 2}
    primary = max(assessments, key=lambda a: rank.get(a["risk"], 2))
    if len(assessments) > 1:
        # Conservative combination for multi-license tags.
        cats = {a["category"] for a in assessments}
        if "non_commercial" in cats:
            primary = next(a for a in assessments if a["category"] == "non_commercial")
        elif "unknown" in cats:
            primary = next(a for a in assessments if a["category"] == "unknown")
        elif "custom" in cats:
            primary = next(a for a in assessments if a["category"] == "custom")

    warnings.extend(primary.get("warnings") or [])
    obligations.extend(primary.get("obligations") or [])
    # Deduplicate preserving order.
    obligations = list(dict.fromkeys(obligations))
    return _result(
        known=bool(primary.get("known")),
        category=str(primary.get("category") or "unknown"),
        commercial_use=str(primary.get("commercial_use") or "unclear"),
        fine_tuning_allowed=str(primary.get("fine_tuning_allowed") or "unknown"),
        risk=str(primary.get("risk") or "high"),
        name=primary.get("name"),
    )


def license_from_card_data(card_data: Any, tags: Iterable[Any] = ()) -> Any:
    """Extract the most authoritative license value from cardData/tags."""
    if isinstance(card_data, dict):
        val = card_data.get("license")
        if val:
            return val
        # Sometimes a list of license ids or license_name/license_link pair.
        if card_data.get("license_name"):
            return card_data.get("license_name")
    ids = license_ids_from_tags(tags)
    return ids[0] if len(ids) == 1 else (ids or "")
