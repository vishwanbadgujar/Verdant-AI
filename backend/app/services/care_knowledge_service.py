"""Curated, evidence-based disease care knowledge base service for VERDANT AI.

Loads and strictly validates ``backend/app/knowledge/mvp_15_care.json`` once at
application startup against ``class_to_index.json`` and ``HUMAN_READABLE_LABELS``.

Security & safety guarantees:
  - Strict server-side eligibility gating: disease-specific care guidance is
    returned ONLY when the prediction is verified in-distribution by the RMD
    OOD detector AND exceeds the provisional uncertainty threshold.
  - Zero disease-specific text is returned for out-of-distribution, uncertain,
    or unscreened (OOD-unavailable) predictions.
  - Automated startup safety lint rejects pesticide dosages, chemical spray
    prescriptions, and unsupported biological-recovery claims.
  - Public class listing exposes metadata only, never complete care entries.
"""

from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import re
from typing import Any, Final
from urllib.parse import urlparse

from app.services.inference_service import HUMAN_READABLE_LABELS

BACKEND_DIR: Final[Path] = Path(__file__).resolve().parents[2]
DEFAULT_KB_PATH: Final[Path] = BACKEND_DIR / "app" / "knowledge" / "mvp_15_care.json"
DEFAULT_CLASS_MAP_PATH: Final[Path] = (
    BACKEND_DIR / "artifacts" / "efficientnet_b0_mvp15" / "class_to_index.json"
)
EXPECTED_SCHEMA_VERSION: Final[str] = "1.0.0"
EXPECTED_NUM_CLASSES: Final[int] = 15

VALID_CATEGORIES: Final[frozenset[str]] = frozenset(
    {"fungal", "oomycete", "bacterial", "viral", "pest", "healthy"}
)
VALID_RISK_LEVELS: Final[frozenset[str]] = frozenset({"none", "low", "moderate", "high"})
VALID_ESCALATION_LEVELS: Final[frozenset[str]] = frozenset({"routine", "prompt", "urgent"})
VALID_JURISDICTIONS: Final[frozenset[str]] = frozenset({"india", "international"})

REQUIRED_ENTRY_LIST_FIELDS: Final[tuple[str, ...]] = (
    "visual_check_notes",
    "immediate_inspection",
    "cultural_practices",
    "prevention",
    "escalation_guidance",
    "non_chemical_notes",
)
REQUIRED_SOURCE_FIELDS: Final[tuple[str, ...]] = (
    "institution",
    "title",
    "domain",
    "url",
    "jurisdiction",
    "evidence_scope",
    "verified_date",
)

# Conservative anti-dosage and anti-prescription patterns.
DOSAGE_SAFETY_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    ("ml_per_volume", re.compile(r"\b\d+(?:\.\d+)?\s*(?:ml|millilit(?:er|re)s?)\s*(?:/|per)\s*(?:l|liter|litre|ac|acre|ha|hectare)\b", re.I)),
    ("g_per_volume", re.compile(r"\b\d+(?:\.\d+)?\s*(?:g|grams?)\s*(?:/|per)\s*(?:l|liter|litre|kg|kilogram|ac|acre|ha|hectare)\b", re.I)),
    ("kg_per_area", re.compile(r"\b\d+(?:\.\d+)?\s*(?:kg|kilograms?)\s*(?:/|per)\s*(?:ac|acre|ha|hectare)\b", re.I)),
    ("oz_per_gal", re.compile(r"\b\d+(?:\.\d+)?\s*(?:fl\.?\s*)?(?:oz|ounces?)\s*(?:/|per)\s*gal(?:lon)?\b", re.I)),
    ("lb_per_acre", re.compile(r"\b\d+(?:\.\d+)?\s*(?:lb|lbs|pounds?)\s*(?:/|per)\s*acre\b", re.I)),
    ("ppm_rate", re.compile(r"\b\d+(?:\.\d+)?\s*(?:ppm|parts?\s+per\s+million)\b", re.I)),
    ("spoon_rate", re.compile(r"\b(?:\d+(?:\.\d+)?|one|two|three|four|five|half)\s*(?:tbsp|tsp|tablespoons?|teaspoons?)\b", re.I)),
    ("percent_conc", re.compile(r"\b\d+(?:\.\d+)?(?:\s*%|\s+(?:percent|per\s+cent)\b)", re.I)),
    ("at_rate_syntax", re.compile(r"@\s*\d+(?:\.\d+)?\s*(?:ml|g|kg|oz|lb|%)", re.I)),
    ("spray_interval_rx", re.compile(r"\bspray\s+(?:every|at)\s+\d+\s*(?:-\s*\d+\s*)?days?\b", re.I)),
)

# Blocks claims promising cure or proven biological recovery from photos.
CLAUSE_BREAK_RE: Final[re.Pattern[str]] = re.compile(
    r"[.!?;:,]|\b(?:but|however|yet|although|though|whereas|while|and)\b",
    re.I,
)
NEGATION_PREFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:not|cannot|can't|never|no|neither|nor|without|don't|doesn't|won't|do\s+not|does\s+not)\b",
    re.I,
)
MAX_NEGATION_LOOKBACK_CHARS: Final[int] = 60
UNSUPPORTED_CLAIM_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    ("guaranteed_recovery", re.compile(r"\bguarantee[sd]?\s+recovery\b", re.I)),
    ("proves_recovery", re.compile(r"\bprove[sd]?\s+(?:biological\s+)?recovery\b", re.I)),
    ("hundred_percent_cure", re.compile(r"\b100%\s*cure\b", re.I)),
    ("will_cure", re.compile(r"\bwill\s+cure\b", re.I)),
    ("eradicates_disease", re.compile(r"\beradicate[sd]?\s+(?:the\s+)?(?:disease|infection)\b", re.I)),
)

DEFAULT_SAFE_DISCLAIMER: Final[str] = (
    "Educational care guidance based on verified agricultural extension sources. "
    "It is not a certified agronomic diagnosis or prescription. Archival agricultural "
    "pages linked as references may contain outdated, hazardous, or region-restricted "
    "chemical recommendations; never apply any chemical product without verifying "
    "current CIBRC registration (in India), local regulatory approval, and official "
    "label instructions. Consult a qualified agronomist, Krishi Vigyan Kendra (KVK), "
    "or local agricultural extension service before taking disease-specific or chemical "
    "management action."
)

WITHHELD_MESSAGES: Final[dict[str, str]] = {
    "out_of_distribution": (
        "No disease-specific care guidance was generated because this image was "
        "screened as outside the supported crops (Tomato, Potato, Bell Pepper)."
    ),
    "ood_screening_unavailable": (
        "Disease-specific care guidance is withheld because unsupported-plant (OOD) "
        "screening was unavailable. Verify the crop manually before acting."
    ),
    "uncertain_prediction": (
        "Disease-specific care guidance is withheld because model confidence is below "
        "the provisional engineering threshold. Retake a clear, well-lit leaf photo or "
        "consult an agricultural specialist."
    ),
    "knowledge_base_unavailable": (
        "Curated disease care guidance is currently unavailable. Consult a qualified "
        "agronomist, KVK, or local agricultural extension service for advice."
    ),
    "unknown_class": (
        "No curated care entry exists for the predicted label. Consult a qualified "
        "agronomist or local agricultural extension service for advice."
    ),
    "prediction_unavailable": (
        "Disease-specific care guidance cannot be generated without a valid prediction."
    ),
}


class CareKnowledgeLoadError(RuntimeError):
    """Raised when the disease care knowledge base fails strict startup validation."""


def _require_non_empty_str(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CareKnowledgeLoadError(f"Expected non-empty string for {context}.")
    return value.strip()


def _require_non_empty_str_list(value: Any, context: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise CareKnowledgeLoadError(f"Expected non-empty list for {context}.")
    cleaned: list[str] = []
    for idx, item in enumerate(value):
        cleaned.append(_require_non_empty_str(item, f"{context}[{idx}]"))
    return cleaned


def _lint_text_safety(text: str, context: str) -> None:
    """Reject dosage syntax, spray schedules, and unsupported recovery claims."""
    for name, pattern in DOSAGE_SAFETY_PATTERNS:
        match = pattern.search(text)
        if match:
            raise CareKnowledgeLoadError(
                f"Safety lint violation ({name}) in {context}: matched {match.group(0)!r}."
            )
    for name, pattern in UNSUPPORTED_CLAIM_PATTERNS:
        for match in pattern.finditer(text):
            # Only allow an explicit negation inside the SAME simple sub-clause
            # (never across punctuation like commas/semicolons or conjunctions
            # like "but"/"and"/"however"/"yet").
            window_start = max(0, match.start() - MAX_NEGATION_LOOKBACK_CHARS)
            local_prefix = text[window_start : match.start()]
            breaks = list(CLAUSE_BREAK_RE.finditer(local_prefix))
            sub_clause = local_prefix[breaks[-1].end() :] if breaks else local_prefix
            if NEGATION_PREFIX_RE.search(sub_clause):
                continue
            raise CareKnowledgeLoadError(
                f"Safety lint violation ({name}) in {context}: matched {match.group(0)!r}."
            )


def _validate_source(source: Any, context: str) -> dict[str, str]:
    if not isinstance(source, dict):
        raise CareKnowledgeLoadError(f"Expected object for {context}.")

    cleaned: dict[str, str] = {}
    for field_name in REQUIRED_SOURCE_FIELDS:
        cleaned[field_name] = _require_non_empty_str(source.get(field_name), f"{context}.{field_name}")

    if cleaned["jurisdiction"] not in VALID_JURISDICTIONS:
        raise CareKnowledgeLoadError(
            f"Invalid jurisdiction {cleaned['jurisdiction']!r} in {context}; "
            f"expected one of {sorted(VALID_JURISDICTIONS)}."
        )

    parsed = urlparse(cleaned["url"])
    if parsed.scheme != "https" or not parsed.netloc:
        raise CareKnowledgeLoadError(
            f"Source URL in {context} must be a direct HTTPS URL, got {cleaned['url']!r}."
        )
    if "vertexaisearch.cloud.google.com" in parsed.netloc.lower():
        raise CareKnowledgeLoadError(
            f"Source URL in {context} must be a direct canonical URL, not a search redirect."
        )

    expected_domain = cleaned["domain"].lower().removeprefix("www.")
    actual_host = parsed.netloc.lower().removeprefix("www.")
    if actual_host != expected_domain and not actual_host.endswith("." + expected_domain):
        raise CareKnowledgeLoadError(
            f"Source URL host {actual_host!r} does not match domain {expected_domain!r} in {context}."
        )
    return cleaned


def _validate_entry(class_key: str, entry: Any) -> dict[str, Any]:
    ctx = f"entries[{class_key!r}]"
    if not isinstance(entry, dict):
        raise CareKnowledgeLoadError(f"Expected object for {ctx}.")

    class_name = _require_non_empty_str(entry.get("class_name"), f"{ctx}.class_name")
    if class_name != class_key:
        raise CareKnowledgeLoadError(
            f"Entry key mismatch: key {class_key!r} != class_name {class_name!r}."
        )

    plant_name = _require_non_empty_str(entry.get("plant_name"), f"{ctx}.plant_name")
    disease_name = _require_non_empty_str(entry.get("disease_name"), f"{ctx}.disease_name")
    if class_key in HUMAN_READABLE_LABELS:
        expected_plant, expected_disease = HUMAN_READABLE_LABELS[class_key]
        if (plant_name, disease_name) != (expected_plant, expected_disease):
            raise CareKnowledgeLoadError(
                f"Display name mismatch for {class_key!r}: "
                f"expected {(expected_plant, expected_disease)}, got {(plant_name, disease_name)}."
            )

    category = _require_non_empty_str(entry.get("category"), f"{ctx}.category")
    if category not in VALID_CATEGORIES:
        raise CareKnowledgeLoadError(
            f"Invalid category {category!r} in {ctx}; expected one of {sorted(VALID_CATEGORIES)}."
        )

    risk = _require_non_empty_str(entry.get("contagious_spread_risk"), f"{ctx}.contagious_spread_risk")
    if risk not in VALID_RISK_LEVELS:
        raise CareKnowledgeLoadError(
            f"Invalid contagious_spread_risk {risk!r} in {ctx}; expected one of {sorted(VALID_RISK_LEVELS)}."
        )

    escalation = _require_non_empty_str(entry.get("escalation_level"), f"{ctx}.escalation_level")
    if escalation not in VALID_ESCALATION_LEVELS:
        raise CareKnowledgeLoadError(
            f"Invalid escalation_level {escalation!r} in {ctx}; "
            f"expected one of {sorted(VALID_ESCALATION_LEVELS)}."
        )

    is_healthy_label = class_key.lower().endswith("___healthy")
    pathogen = entry.get("pathogen_or_agent")
    if is_healthy_label:
        if category != "healthy" or escalation != "routine" or risk != "none" or pathogen is not None:
            raise CareKnowledgeLoadError(
                f"Healthy class {class_key!r} must have category='healthy', "
                f"escalation_level='routine', contagious_spread_risk='none', pathogen_or_agent=null."
            )
    else:
        if category == "healthy":
            raise CareKnowledgeLoadError(f"Non-healthy class {class_key!r} cannot have category='healthy'.")
        pathogen = _require_non_empty_str(pathogen, f"{ctx}.pathogen_or_agent")

    summary = _require_non_empty_str(entry.get("summary"), f"{ctx}.summary")
    regional_note = _require_non_empty_str(entry.get("regional_note"), f"{ctx}.regional_note")
    visual_tracking_note = _require_non_empty_str(
        entry.get("visual_tracking_note"), f"{ctx}.visual_tracking_note"
    )
    _lint_text_safety(summary, f"{ctx}.summary")
    _lint_text_safety(regional_note, f"{ctx}.regional_note")
    _lint_text_safety(visual_tracking_note, f"{ctx}.visual_tracking_note")

    lists: dict[str, list[str]] = {}
    for field_name in REQUIRED_ENTRY_LIST_FIELDS:
        values = _require_non_empty_str_list(entry.get(field_name), f"{ctx}.{field_name}")
        for idx, text in enumerate(values):
            _lint_text_safety(text, f"{ctx}.{field_name}[{idx}]")
        lists[field_name] = values

    raw_sources = entry.get("sources")
    if not isinstance(raw_sources, list) or not raw_sources:
        raise CareKnowledgeLoadError(f"Expected non-empty sources list for {ctx}.")
    sources = [_validate_source(src, f"{ctx}.sources[{i}]") for i, src in enumerate(raw_sources)]

    return {
        "class_name": class_name,
        "plant_name": plant_name,
        "disease_name": disease_name,
        "is_healthy": is_healthy_label,
        "category": category,
        "pathogen_or_agent": pathogen,
        "contagious_spread_risk": risk,
        "escalation_level": escalation,
        "summary": summary,
        **lists,
        "regional_note": regional_note,
        "visual_tracking_note": visual_tracking_note,
        "sources": sources,
    }


class CareKnowledgeService:
    """Startup-validated care knowledge base with strict server-side eligibility gating."""

    def __init__(
        self,
        kb_path: Path | None = None,
        class_map_path: Path | None = None,
        expected_num_classes: int = EXPECTED_NUM_CLASSES,
    ) -> None:
        env_kb_path = os.getenv("VERDANT_KB_PATH")
        env_class_map_path = os.getenv("VERDANT_CLASS_MAP_PATH")

        self.kb_path = Path(kb_path or env_kb_path or DEFAULT_KB_PATH)
        self.class_map_path = Path(class_map_path or env_class_map_path or DEFAULT_CLASS_MAP_PATH)
        self.expected_num_classes = expected_num_classes

        self.is_loaded: bool = False
        self.schema_version: str = ""
        self.kb_version: str = ""
        self.last_reviewed: str = ""
        self.geographic_context: str = ""
        self.disclaimer: str = DEFAULT_SAFE_DISCLAIMER
        self.entries: dict[str, dict[str, Any]] = {}
        self.class_order: list[str] = []

    def load(self) -> None:
        """Load and strictly validate the JSON knowledge base once at startup."""
        if self.is_loaded:
            return

        if not self.kb_path.is_file():
            raise CareKnowledgeLoadError(f"Care knowledge base file not found: {self.kb_path}")
        if not self.class_map_path.is_file():
            raise CareKnowledgeLoadError(f"Class mapping file not found: {self.class_map_path}")

        try:
            class_map_raw = json.loads(self.class_map_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CareKnowledgeLoadError(
                f"Failed to read class mapping {self.class_map_path}: {exc}"
            ) from exc

        if not isinstance(class_map_raw, dict) or len(class_map_raw) != self.expected_num_classes:
            raise CareKnowledgeLoadError(
                f"Expected {self.expected_num_classes} classes in {self.class_map_path}."
            )
        expected_classes = set(class_map_raw.keys())

        try:
            payload = json.loads(self.kb_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CareKnowledgeLoadError(
                f"Failed to parse knowledge base JSON {self.kb_path}: {exc}"
            ) from exc

        if not isinstance(payload, dict):
            raise CareKnowledgeLoadError("Knowledge base root must be a JSON object.")

        schema_version = _require_non_empty_str(payload.get("schema_version"), "schema_version")
        if schema_version != EXPECTED_SCHEMA_VERSION:
            raise CareKnowledgeLoadError(
                f"Unsupported KB schema_version {schema_version!r}; expected {EXPECTED_SCHEMA_VERSION!r}."
            )

        kb_version = _require_non_empty_str(payload.get("kb_version"), "kb_version")
        last_reviewed = _require_non_empty_str(payload.get("last_reviewed"), "last_reviewed")
        geographic_context = _require_non_empty_str(
            payload.get("geographic_context"), "geographic_context"
        )

        policy = payload.get("policy")
        if not isinstance(policy, dict):
            raise CareKnowledgeLoadError("Knowledge base 'policy' must be a JSON object.")
        for flag in (
            "no_pesticide_dosages",
            "no_biological_recovery_claims",
            "require_in_distribution_screening",
            "require_above_uncertainty_threshold",
        ):
            if policy.get(flag) is not True:
                raise CareKnowledgeLoadError(f"Knowledge base policy.{flag} must be true.")
        disclaimer = _require_non_empty_str(policy.get("disclaimer"), "policy.disclaimer")
        _lint_text_safety(disclaimer, "policy.disclaimer")

        raw_entries = payload.get("entries")
        if not isinstance(raw_entries, dict):
            raise CareKnowledgeLoadError("Knowledge base 'entries' must be a JSON object.")

        actual_classes = set(raw_entries.keys())
        missing = sorted(expected_classes - actual_classes)
        extra = sorted(actual_classes - expected_classes)
        if missing or extra:
            raise CareKnowledgeLoadError(
                f"Knowledge base classes do not match class_to_index.json "
                f"(missing={missing}, extra={extra})."
            )

        validated_entries: dict[str, dict[str, Any]] = {}
        for class_key in sorted(expected_classes, key=lambda k: int(class_map_raw[k])):
            validated_entries[class_key] = _validate_entry(class_key, raw_entries[class_key])

        self.schema_version = schema_version
        self.kb_version = kb_version
        self.last_reviewed = last_reviewed
        self.geographic_context = geographic_context
        self.disclaimer = disclaimer
        self.entries = validated_entries
        self.class_order = list(validated_entries.keys())
        self.is_loaded = True

    def _withheld(self, status: str, reason: str) -> dict[str, Any]:
        """Build an explicit non-eligible/unavailable response with zero care content."""
        return {
            "available": False,
            "status": status,
            "reason": reason,
            "kb_version": self.kb_version or None,
            "message": WITHHELD_MESSAGES.get(
                reason,
                "Disease-specific care guidance is unavailable for this prediction.",
            ),
            "disclaimer": self.disclaimer,
        }

    def resolve_care_guidance(self, prediction: dict[str, Any] | None) -> dict[str, Any]:
        """Return curated care guidance ONLY when every eligibility gate passes."""
        if not self.is_loaded:
            return self._withheld("unavailable", "knowledge_base_unavailable")
        if not isinstance(prediction, dict):
            return self._withheld("not_eligible", "prediction_unavailable")

        pred_status = prediction.get("prediction_status")
        diag_available = prediction.get("diagnosis_available")
        ood = prediction.get("ood") if isinstance(prediction.get("ood"), dict) else {}
        uncertainty = (
            prediction.get("uncertainty") if isinstance(prediction.get("uncertainty"), dict) else {}
        )

        # Gate 1: Out-of-distribution always takes highest priority.
        if (
            pred_status == "out_of_distribution"
            or ood.get("status") == "out_of_distribution"
            or ood.get("is_ood") is True
            or uncertainty.get("status") == "out_of_distribution"
            or diag_available is False
        ):
            return self._withheld("not_eligible", "out_of_distribution")

        # Gate 2: Require verified in-distribution RMD screening.
        # Note: inference_service sets prediction_status="above_threshold" even when
        # OOD artifact loading fails, so this explicit OOD check is mandatory.
        if (
            ood.get("available") is not True
            or ood.get("status") != "in_distribution"
            or ood.get("is_ood") is not False
        ):
            return self._withheld("unavailable", "ood_screening_unavailable")

        # Gate 3: Require confident prediction above the provisional engineering threshold.
        if (
            diag_available is not True
            or pred_status != "above_threshold"
            or uncertainty.get("is_uncertain") is not False
            or uncertainty.get("status") != "above_threshold"
        ):
            return self._withheld("not_eligible", "uncertain_prediction")

        # Gate 4: Require exact curated entry match.
        predicted_class = prediction.get("predicted_class")
        if not isinstance(predicted_class, str) or predicted_class not in self.entries:
            return self._withheld("unavailable", "unknown_class")

        entry = deepcopy(self.entries[predicted_class])
        return {
            "available": True,
            "status": "available",
            "reason": None,
            "kb_version": self.kb_version,
            "schema_version": self.schema_version,
            "geographic_context": self.geographic_context,
            "last_reviewed": self.last_reviewed,
            **entry,
            "disclaimer": self.disclaimer,
        }

    def list_class_metadata(self) -> list[dict[str, Any]]:
        """Return non-prescriptive metadata only for the supported MVP classes."""
        if not self.is_loaded:
            return []
        return [
            {
                "class_name": entry["class_name"],
                "plant_name": entry["plant_name"],
                "disease_name": entry["disease_name"],
                "category": entry["category"],
                "escalation_level": entry["escalation_level"],
                "is_healthy": entry["is_healthy"],
                "kb_version": self.kb_version,
            }
            for cls_name in self.class_order
            for entry in (self.entries[cls_name],)
        ]
