"""Configuration shared by the wake detector and the management panel."""


def normalize_wake_word(value):
    word = "".join(value.split()).replace("，", "").replace(",", "") if isinstance(value, str) else ""
    if not word:
        raise ValueError("请输入唤醒词")
    return word


def keyword_token_thresholds(kws, word):
    overrides = {}
    for field in ("suffix_thresholds", "token_thresholds"):
        by_word = kws.get(field, {})
        if not isinstance(by_word, dict):
            raise ValueError(f"models.kws.{field} must map wake words to per-character thresholds")
        characters = by_word.get(word, {})
        if not isinstance(characters, dict):
            raise ValueError(f"models.kws.{field} for {word} must be a mapping")
        for character, minimum in characters.items():
            if (not isinstance(character, str) or len(character) != 1 or character not in word
                    or type(minimum) not in (int, float) or not 0 < minimum <= 1):
                raise ValueError(f"Invalid KWS threshold for {character!r} in {word}")
        overrides.update(characters)
    return overrides
