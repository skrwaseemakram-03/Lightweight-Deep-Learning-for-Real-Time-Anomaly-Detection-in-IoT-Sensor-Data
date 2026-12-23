from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


FAMILY_LABELS = {"benign": 0, "mirai": 1, "bashlite": 2}
BINARY_LABELS = {"benign": 0, "mirai": 1, "bashlite": 1}

ATTACK_KEYWORDS = {
    "benign": {"benign": "benign"},
    "mirai": {
        "ack": "ack",
        "scan": "scan",
        "syn": "syn",
        "udpplain": "udp_plain",
        "udp_plain": "udp_plain",
        "udp": "udp",
    },
    "bashlite": {
        "combo": "combo",
        "junk": "junk",
        "scan": "scan",
        "tcp": "tcp",
        "udp": "udp",
    },
}


@dataclass(frozen=True)
class FileLabel:
    family: str
    attack_category: str
    binary_label: int
    multiclass_label: int


def normalise_path_text(path: Path) -> str:
    return "_".join(part.lower().replace("-", "_").replace(".", "_") for part in path.parts)


def infer_label(path: Path) -> FileLabel:
    text = normalise_path_text(path)
    if "benign" in text:
        family = "benign"
        attack = "benign"
    elif "mirai" in text:
        family = "mirai"
        attack = _match_attack(text, family)
    elif "bashlite" in text or "gafgyt" in text:
        family = "bashlite"
        attack = _match_attack(text, family)
    else:
        raise ValueError(f"Cannot infer traffic family from path: {path}")
    return FileLabel(
        family=family,
        attack_category=attack,
        binary_label=BINARY_LABELS[family],
        multiclass_label=FAMILY_LABELS[family],
    )


def _match_attack(text: str, family: str) -> str:
    for keyword, attack in ATTACK_KEYWORDS[family].items():
        if keyword in text:
            return attack
    raise ValueError(f"Cannot infer {family} attack category from path text: {text}")
