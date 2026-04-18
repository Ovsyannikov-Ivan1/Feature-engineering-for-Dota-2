from __future__ import annotations

import collections
import collections.abc
import inspect
import re
from functools import lru_cache

import numpy as np
import pandas as pd


TOKEN_RE = re.compile(r"[a-zа-яё]+", re.IGNORECASE)
HAS_LETTER_RE = re.compile(r"[a-zа-яё]", re.IGNORECASE)
REPEAT_RE = re.compile(r"(.)\1{2,}")
PROFANITY_RE = re.compile(
    r"(?:"
    r"сос(?:ать|ал[аи]?|ет|ё[тш]|ешь|ут|ите)?|"
    r"(?:вы|на|за|про|по)?[её]б(?:ан(?:ый|ая|ое|ые)?|а(?:ть|л[аио]?|н[ау]?л[аио]?)?|"
    r"н(?:ый|ая|ое|ые)?|(?:у|е)?т|(?:ош|аш)ить)?|"
    r"бля(?:д(?:ь|ина|ство)?)?|"
    r"жоп(?:а|ой|у|е|ы)?|"
    r"пос?рат(?:ь|ься|ил[аио]?|ят|ишь)?|"
    r"(?:твою|вашу|их) мать"
    r")",
    flags=re.IGNORECASE,
)
AGGRESSION_RE = re.compile(
    r"(?:"
    r"дебил(?:ы|ка|ом)?|даун(?:ы|ом)?|урод(?:ы|ина)?|мраз(?:ь|и|ота)|твар(?:ь|ина)|"
    r"скотин(?:а|ы)|чмо|лох(?:и|ов)?|лошар(?:а|ы)|падл(?:а|ы)|суч?к?а|п[её]с(?:ы|ина)?|"
    r"кретин(?:ы|ом)?|придур(?:ок|ки|ошный)?|отмороз(?:ок|ки)|moron|idiot|feeder|фидер"
    r")",
    flags=re.IGNORECASE,
)
RU_STOPWORDS = {
    "и", "в", "во", "на", "но", "а", "не", "что", "это", "как", "к", "по", "за", "из", "у", "же",
    "ты", "вы", "мы", "он", "она", "они", "бы", "быть", "to", "the", "of", "is", "are", "am", "be",
}


def _ensure_pymorphy2_compat() -> None:
    collections.Mapping = collections.abc.Mapping
    collections.MutableMapping = collections.abc.MutableMapping
    if not hasattr(inspect, "getargspec"):
        def _compat(func):
            spec = inspect.getfullargspec(func)
            return spec.args, spec.varargs, spec.varkw, spec.defaults
        inspect.getargspec = _compat


class ChatLemmatizer:
    def __init__(self, *, use_lemmas: bool = True) -> None:
        self.use_lemmas = bool(use_lemmas)
        self.backend_name_ = "regex"
        self._morph = None
        self._tokenizer = None

        try:
            from nltk.tokenize import TweetTokenizer
            self._tokenizer = TweetTokenizer(reduce_len=True)
            self.backend_name_ = "tweet"
        except Exception:
            self._tokenizer = None

        if self.use_lemmas:
            try:
                _ensure_pymorphy2_compat()
                import pymorphy2
                self._morph = pymorphy2.MorphAnalyzer()
                self.backend_name_ = f"{self.backend_name_}+pymorphy2"
            except Exception:
                self._morph = None

    @staticmethod
    def _normalize_token(token: str) -> str:
        return REPEAT_RE.sub(r"\1\1", token.lower())

    @lru_cache(maxsize=200_000)
    def _lemmatize_token(self, token: str) -> str:
        if self._morph is None:
            return token
        try:
            return self._morph.parse(token)[0].normal_form
        except Exception:
            return token

    def tokenize(self, text) -> list[str]:
        if pd.isna(text) or not str(text).strip():
            return []

        raw_text = str(text).replace("|", " ").lower()
        raw_text = re.sub(r"https?://\S+|www\.\S+", " ", raw_text)

        if self._tokenizer is not None:
            raw_tokens = self._tokenizer.tokenize(raw_text)
            tokens = [
                self._normalize_token(token)
                for token in raw_tokens
                if HAS_LETTER_RE.search(token)
            ]
        else:
            tokens = [self._normalize_token(token) for token in TOKEN_RE.findall(raw_text)]

        tokens = [token for token in tokens if len(token) > 1 and token not in RU_STOPWORDS]
        if self.use_lemmas:
            tokens = [self._lemmatize_token(token) for token in tokens]
        return [token for token in tokens if token and token not in RU_STOPWORDS]

    def preprocess(self, text) -> str:
        return " ".join(self.tokenize(text))


def extract_chat_stats(text, *, preprocessor: ChatLemmatizer | None = None) -> dict[str, float]:
    raw_text = "" if pd.isna(text) else str(text)
    if preprocessor is None:
        preprocessor = ChatLemmatizer(use_lemmas=False)
    tokens = preprocessor.tokenize(raw_text)
    raw_messages = [chunk.strip() for chunk in raw_text.split("|") if chunk.strip()]

    return {
        "msg_count": float(len(raw_messages)),
        "token_count": float(len(tokens)),
        "unique_ratio": float(len(set(tokens)) / max(len(tokens), 1)),
        "caps_share": float(sum(ch.isupper() for ch in raw_text) / max(sum(ch.isalpha() for ch in raw_text), 1)),
        "exclamation_count": float(raw_text.count("!")),
        "question_count": float(raw_text.count("?")),
        "profanity_hits": float(len(PROFANITY_RE.findall(raw_text))),
        "aggression_hits": float(len(AGGRESSION_RE.findall(raw_text))),
    }


def build_chat_feature_frame(
    chat_df: pd.DataFrame | None,
    *,
    use_lemmas: bool = True,
) -> tuple[pd.DataFrame, ChatLemmatizer]:
    if chat_df is None:
        chat_df = pd.DataFrame(columns=["match_id", "radiant_chat", "dire_chat"])

    chat = chat_df[["match_id", "radiant_chat", "dire_chat"]].copy()
    chat["radiant_chat"] = chat["radiant_chat"].fillna("")
    chat["dire_chat"] = chat["dire_chat"].fillna("")

    processor = ChatLemmatizer(use_lemmas=use_lemmas)
    chat["radiant_chat_clean"] = chat["radiant_chat"].map(processor.preprocess)
    chat["dire_chat_clean"] = chat["dire_chat"].map(processor.preprocess)

    radiant_stats = chat["radiant_chat"].map(
        lambda text: extract_chat_stats(text, preprocessor=processor)
    ).apply(pd.Series).add_prefix("radiant_")
    dire_stats = chat["dire_chat"].map(
        lambda text: extract_chat_stats(text, preprocessor=processor)
    ).apply(pd.Series).add_prefix("dire_")
    chat = pd.concat([chat, radiant_stats, dire_stats], axis=1)

    for feature in [
        "msg_count", "token_count", "unique_ratio", "caps_share",
        "exclamation_count", "question_count", "profanity_hits", "aggression_hits",
    ]:
        chat[f"delta_{feature}"] = chat[f"radiant_{feature}"] - chat[f"dire_{feature}"]

    return chat, processor
