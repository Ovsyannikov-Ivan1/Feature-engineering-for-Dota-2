from __future__ import annotations

import re

import pandas as pd


TACTICAL_CHAT_PATTERNS = {
    "lane": [
        r"\bmid(?:dle|lane)?\b",
        r"\btop\b",
        r"\bbot(?:tom)?\b",
        r"\bofflane\b",
        r"\bsafelane\b",
        r"\blane[s]?\b",
        r"\bмид\w*\b",
        r"\bтоп\w*\b",
        r"\bбот\w*\b",
        r"\bлинии?\b",
        r"\bлейн\w*\b",
        r"\bлайн\w*\b",
        r"\bхард\w*\b",
        r"\bизи\w*\b",
    ],
    "push": [
        r"\bpush(?:ing|ed)?\b",
        r"\bsplit\s+push(?:ing)?\b",
        r"\bsiege\b",
        r"\btower[s]?\b",
        r"\brax\b",
        r"\bbarrack[s]?\b",
        r"\bthrone\b",
        r"\bhigh\s*ground\b",
        r"\bhg\b",
        r"\bпуш\w*\b",
        r"\bсплит\s*пуш\w*\b",
        r"\bвышк\w*\b",
        r"\bбарак\w*\b",
        r"\bтрон\w*\b",
        r"\bхг\b",
        r"\bхайграунд\w*\b",
        r"\bзаход\w*\b",
    ],
    "fight": [
        r"\battack(?:ing)?\b",
        r"\bfight(?:ing)?\b",
        r"\bteamfight\b",
        r"\bengage\b",
        r"\bjump\b",
        r"\bburst\b",
        r"\bfocus\b",
        r"\bdive\b",
        r"\bcollapse\b",
        r"\bатак\w*\b",
        r"\bфайт\w*\b",
        r"\bдрак\w*\b",
        r"\bиниц\w*\b",
        r"\bврыв\w*\b",
        r"\bфокус\w*\b",
        r"\bдайв\w*\b",
    ],
    "vision": [
        r"\bward(?:s|ing)?\b",
        r"\bobserver[s]?\b",
        r"\bobs\b",
        r"\bsentry\b",
        r"\bdeward(?:ing)?\b",
        r"\bdetect(?:ion)?\b",
        r"\bdust\b",
        r"\bgem\b",
        r"\bvision\b",
        r"\bвард\w*\b",
        r"\bобс\b",
        r"\bобсервер\w*\b",
        r"\bсентр\w*\b",
        r"\bдевард\w*\b",
        r"\bдетек\w*\b",
        r"\bдаст\w*\b",
        r"\bгем\w*\b",
        r"\bвиж\w*\b",
    ],
    "smoke_gank": [
        r"\bsmoke\b",
        r"\bsmoked\b",
        r"\bgank(?:ing)?\b",
        r"\brotate(?:d|s|ing)?\b",
        r"\brotation[s]?\b",
        r"\broam(?:ing)?\b",
        r"\bpick\s*off\b",
        r"\bсмок\w*\b",
        r"\bганг\w*\b",
        r"\bганк\w*\b",
        r"\bротац\w*\b",
        r"\bроум\w*\b",
        r"\bпикоф\w*\b",
    ],
    "rosh": [
        r"\brosh(?:an)?\b",
        r"\brs\b",
        r"\baegis\b",
        r"\bcheese\b",
        r"\btormentor\b",
        r"\bpit\b",
        r"\bрош\w*\b",
        r"\bаегис\w*\b",
        r"\bчиз\w*\b",
        r"\bтерзател\w*\b",
        r"\bям[аеу]\b",
        r"\bпит\b",
    ],
    "economy": [
        r"\bfarm(?:ing|ed)?\b",
        r"\bstack(?:ing|ed)?\b",
        r"\bpull(?:ing|ed)?\b",
        r"\bjungl(?:e|ing)\b",
        r"\bcamp[s]?\b",
        r"\btriangle\b",
        r"\bancient[s]?\b",
        r"\bfарм\w*\b",
        r"\bстак\w*\b",
        r"\bотвод\w*\b",
        r"\bлес\w*\b",
        r"\bкемп\w*\b",
        r"\bтреуг\w*\b",
        r"\bэншент\w*\b",
    ],
    "defense": [
        r"\bdef(?:end|ending|ense)?\b",
        r"\bback\b",
        r"\bretreat\b",
        r"\bsave\b",
        r"\btp\b",
        r"\bteleport\b",
        r"\bbuyback\b",
        r"\bbb\b",
        r"\bglyph\b",
        r"\bhold\b",
        r"\bдеф\w*\b",
        r"\bназад\b",
        r"\bотход\w*\b",
        r"\bсейв\w*\b",
        r"\bтп\b",
        r"\bбайбек\w*\b",
        r"\bглиф\w*\b",
        r"\bхолд\w*\b",
    ],
    "runes": [
        r"\brune[s]?\b",
        r"\bwisdom\b",
        r"\bbounty\b",
        r"\blotus\b",
        r"\bwatcher\b",
        r"\btwin\s+gate\b",
        r"\bportal\b",
        r"\bdd\b",
        r"\bhaste\b",
        r"\binvis(?:ible)?\b",
        r"\bрун\w*\b",
        r"\bмудрост\w*\b",
        r"\bбаунт\w*\b",
        r"\bлотус\w*\b",
        r"\bвотчер\w*\b",
        r"\bворот\w*\b",
        r"\bпортал\w*\b",
        r"\bдд\b",
        r"\bхаст\w*\b",
        r"\bинвиз\w*\b",
    ],
}

TACTICAL_CHAT_CATEGORIES = tuple(TACTICAL_CHAT_PATTERNS.keys())
TACTICAL_CHAT_FEATURE_COLUMNS = [
    *(f"radiant_tactical_{category}_hits" for category in TACTICAL_CHAT_CATEGORIES),
    *(f"dire_tactical_{category}_hits" for category in TACTICAL_CHAT_CATEGORIES),
    *(f"delta_tactical_{category}_hits" for category in TACTICAL_CHAT_CATEGORIES),
    "radiant_tactical_total_hits",
    "dire_tactical_total_hits",
    "delta_tactical_total_hits",
    "radiant_tactical_unique_categories",
    "dire_tactical_unique_categories",
    "delta_tactical_unique_categories",
]

COMPILED_TACTICAL_PATTERNS = {
    category: [re.compile(pattern, flags=re.IGNORECASE) for pattern in patterns]
    for category, patterns in TACTICAL_CHAT_PATTERNS.items()
}


def normalize_tactical_chat_text(text) -> str:
    if pd.isna(text) or not str(text).strip():
        return ""
    normalized = str(text).lower().replace("|", " ")
    normalized = re.sub(r"https?://\S+|www\.\S+", " ", normalized)
    normalized = re.sub(r"[^a-zа-яё0-9\s]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def extract_tactical_chat_stats(text) -> dict[str, float]:
    normalized = normalize_tactical_chat_text(text)
    stats: dict[str, float] = {}

    total_hits = 0
    total_categories = 0
    for category, patterns in COMPILED_TACTICAL_PATTERNS.items():
        hits = sum(len(pattern.findall(normalized)) for pattern in patterns)
        stats[f"tactical_{category}_hits"] = float(hits)
        total_hits += hits
        if hits > 0:
            total_categories += 1

    stats["tactical_total_hits"] = float(total_hits)
    stats["tactical_unique_categories"] = float(total_categories)
    return stats


def build_tactical_chat_features(chat_df: pd.DataFrame | None) -> pd.DataFrame:
    if chat_df is None:
        return pd.DataFrame(columns=["match_id", *TACTICAL_CHAT_FEATURE_COLUMNS])

    chat = chat_df[["match_id", "radiant_chat", "dire_chat"]].copy()
    chat["radiant_chat"] = chat["radiant_chat"].fillna("")
    chat["dire_chat"] = chat["dire_chat"].fillna("")

    radiant_features = (
        chat["radiant_chat"]
        .map(extract_tactical_chat_stats)
        .apply(pd.Series)
        .add_prefix("radiant_")
    )
    dire_features = (
        chat["dire_chat"]
        .map(extract_tactical_chat_stats)
        .apply(pd.Series)
        .add_prefix("dire_")
    )

    features = pd.concat([chat[["match_id"]], radiant_features, dire_features], axis=1)
    for category in TACTICAL_CHAT_CATEGORIES:
        features[f"delta_tactical_{category}_hits"] = (
            features[f"radiant_tactical_{category}_hits"]
            - features[f"dire_tactical_{category}_hits"]
        )

    features["delta_tactical_total_hits"] = (
        features["radiant_tactical_total_hits"] - features["dire_tactical_total_hits"]
    )
    features["delta_tactical_unique_categories"] = (
        features["radiant_tactical_unique_categories"]
        - features["dire_tactical_unique_categories"]
    )

    return features[["match_id", *TACTICAL_CHAT_FEATURE_COLUMNS]].fillna(0.0)
