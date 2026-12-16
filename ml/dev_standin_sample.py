"""STAND-IN: labelled with PLAIN zxcvbn (no Indic user_inputs). For pipeline testing only. Never report metrics from this data."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import random
from zxcvbn import zxcvbn

# ~150 hardcoded common passwords/words (printable ASCII)
COMMON_WORDS: tuple[str, ...] = (
    "password", "welcome", "iloveyou", "sunshine", "princess", "football",
    "baseball", "dragon", "monkey", "shadow", "master", "superman",
    "michael", "jennifer", "ashley", "jessica", "amanda", "melissa",
    "matthew", "daniel", "andrew", "joshua", "anthony", "robert",
    "william", "david", "richard", "thomas", "charles", "joseph",
    "letmein", "trustno1", "freedom", "whatever", "computer", "internet",
    "chocolate", "butterfly", "diamond", "forever", "angel", "lovely",
    "flower", "summer", "winter", "spring", "autumn", "rainbow",
    "starlight", "moonlight", "midnight", "sunrise", "sunset", "thunder",
    "lightning", "phoenix", "warrior", "knight", "kingdom", "emerald",
    "sapphire", "treasure", "secret", "mystery", "magic", "wonder",
    "dreams", "heaven", "paradise", "silver", "golden", "crystal",
    "tiger", "lion", "eagle", "falcon", "panther", "wolf",
    "dolphin", "penguin", "rabbit", "kitten", "puppy", "monkey",
    "soccer", "cricket", "hockey", "tennis", "guitar", "piano",
    "violin", "music", "melody", "harmony", "rhythm", "dance",
    "matrix", "galaxy", "planet", "rocket", "spaceship", "cosmos",
    "coffee", "cookie", "cupcake", "muffin", "banana", "orange",
    "mango", "cherry", "apple", "strawberry", "blueberry", "peach",
    "happy", "smile", "friend", "family", "brother", "sister",
    "mother", "father", "school", "college", "student", "teacher",
    "hacker", "coding", "python", "admin", "access", "system",
    "server", "network", "security", "winner", "champion", "legend",
    "viking", "spartan", "ninja", "samurai", "pirate", "ranger",
    "blazer", "comet", "meteor", "tornado", "hurricane", "horizon",
)

# STAND-IN list: ~60 transliterated Indian names, cities, and Kannada/Hindi words
STAND_IN_INDIC_WORDS: tuple[str, ...] = (
    "ramesh", "suresh", "mahesh", "ganesh", "rajesh", "dinesh",
    "naresh", "prakash", "rakesh", "manish", "harish", "girish",
    "satish", "mukesh", "lokesh", "karthik", "arjun", "vikram",
    "rohit", "ankit", "priya", "ananya", "kavya", "divya",
    "sneha", "pooja", "deepa", "lakshmi", "shreya", "nandini",
    "belagavi", "bengaluru", "mysuru", "hubballi", "mangaluru", "dharwad",
    "kalaburagi", "shivamogga", "tumakuru", "udupi", "mumbai", "delhi",
    "chennai", "hyderabad", "kolkata", "jaipur", "pune", "kochi",
    "namaskara", "namaste", "dhanyavaada", "dhanyawad", "karnataka", "bharat",
    "kannada", "hindi", "swagat", "shubha", "mitra", "bandhu",
)

# ~200 common English words for Diceware-style passphrases
DICEWARE_WORDS: tuple[str, ...] = (
    "able", "acid", "aged", "also", "area", "army", "away", "baby",
    "back", "ball", "band", "bank", "base", "bath", "bear", "beat",
    "been", "bell", "belt", "best", "bill", "bird", "blow", "blue",
    "boat", "body", "bomb", "bond", "bone", "book", "boom", "born",
    "boss", "both", "bowl", "bulk", "burn", "bush", "busy", "call",
    "calm", "came", "camp", "card", "care", "case", "cash", "cast",
    "cell", "chat", "chip", "city", "club", "coal", "coat", "code",
    "cold", "come", "cook", "cool", "cope", "copy", "core", "cost",
    "crew", "crop", "dark", "data", "date", "dawn", "days", "dead",
    "deal", "dean", "dear", "debt", "deep", "deny", "desk", "dial",
    "diet", "disc", "disk", "does", "done", "door", "dose", "down",
    "draw", "drew", "drop", "drug", "dual", "duke", "dust", "duty",
    "each", "earn", "ease", "east", "easy", "edge", "else", "even",
    "ever", "evil", "exit", "face", "fact", "fail", "fair", "fall",
    "farm", "fast", "fate", "fear", "feed", "feel", "feet", "fell",
    "felt", "file", "fill", "film", "find", "fine", "fire", "firm",
    "fish", "five", "flat", "flow", "food", "foot", "ford", "form",
    "fort", "four", "free", "from", "fuel", "full", "fund", "gain",
    "game", "gate", "gave", "gear", "gene", "gift", "girl", "give",
    "glad", "goal", "goes", "gold", "golf", "gone", "good", "gray",
    "grew", "grey", "grow", "gulf", "hair", "half", "hall", "hand",
    "hang", "hard", "harm", "hate", "have", "head", "hear", "heat",
    "held", "hell", "help", "here", "hero", "high", "hill", "hire",
    "hold", "hole", "holy", "home", "hope", "host", "hour", "huge",
    "hung", "hunt", "hurt", "idea", "inch", "into", "iron", "item",
)

_LEET_SUBS: dict[str, str] = {
    "a": "@",
    "A": "4",
    "o": "0",
    "i": "1",
    "e": "3",
    "s": "$",
    "S": "5",
    "t": "7",
}

_LOWER_DIGITS = "abcdefghijklmnopqrstuvwxyz0123456789"
_MIXED_CHARS = (
    "abcdefghijklmnopqrstuvwxyz"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "0123456789!@#$%^&*-_+="
)
_KB_ROWS = ("1234567890", "qwertyuiop", "asdfghjkl", "zxcvbnm")
_TIERS = ("Weak", "Moderate", "Strong", "Very Strong")
_BASE_QUOTAS = {"Weak": 3000, "Moderate": 2500, "Strong": 2500, "Very Strong": 2000}


def _score_to_tier(score: int) -> str:
    if score <= 1:
        return "Weak"
    if score == 2:
        return "Moderate"
    if score == 3:
        return "Strong"
    return "Very Strong"


def _is_valid_password(pw: str) -> bool:
    if not (1 <= len(pw) <= 128):
        return False
    return all(0x20 <= ord(ch) <= 0x7E for ch in pw)


def _cap_first(word: str) -> str:
    return word[0].upper() + word[1:] if word else word


def _gen_common_variants(rng: random.Random) -> str:
    w = rng.choice(COMMON_WORDS)
    if rng.random() < 0.5:
        w = _cap_first(w)
    kind = rng.randint(0, 3)
    if kind == 0:
        digits = "".join(rng.choice("0123456789") for _ in range(rng.randint(1, 4)))
        return w + digits
    if kind == 1:
        return w + str(rng.randint(1980, 2025))
    if kind == 2:
        return w + rng.choice(("@123", "!", "#", "@1", "!23", "_99"))
    return w + rng.choice(("@", "_", "")) + str(rng.randint(10, 9999))


def _gen_leet_common(rng: random.Random) -> str:
    w = rng.choice(COMMON_WORDS)
    if rng.random() < 0.4:
        w = _cap_first(w)
    chars: list[str] = []
    for ch in w:
        if ch in _LEET_SUBS and rng.random() < 0.7:
            chars.append(_LEET_SUBS[ch])
        elif ch == "a" and rng.random() < 0.5:
            chars.append(rng.choice(("@", "4")))
        elif ch == "s" and rng.random() < 0.5:
            chars.append(rng.choice(("$", "5")))
        else:
            chars.append(ch)
    suffix = rng.choice(("", "!", "123", str(rng.randint(10, 999)), "@12"))
    return "".join(chars) + suffix


def _gen_indic_pattern(rng: random.Random) -> str:
    w = rng.choice(STAND_IN_INDIC_WORDS)
    if rng.random() < 0.5:
        w = _cap_first(w)
    kind = rng.randint(0, 2)
    if kind == 0:
        sep = rng.choice(("@", "_", "#", ""))
        return f"{w}{sep}{rng.randint(1975, 2025)}"
    if kind == 1:
        digits = "".join(rng.choice("0123456789") for _ in range(rng.randint(2, 5)))
        return f"{w}{digits}"
    return f"{w}{rng.choice(('@123', '!123', '#99', '_007'))}"


def _gen_walks_sequences_repeats(rng: random.Random) -> str:
    kind = rng.randint(0, 2)
    if kind == 0:
        row = rng.choice(_KB_ROWS)
        length = rng.randint(4, min(8, len(row)))
        start = rng.randint(0, len(row) - length)
        walk = row[start : start + length]
        if rng.random() < 0.5:
            walk = walk[::-1]
        if rng.random() < 0.3:
            walk = _cap_first(walk)
        return walk + rng.choice(("", "123", "!", str(rng.randint(1, 99))))
    if kind == 1:
        alpha = "abcdefghijklmnopqrstuvwxyz" if rng.random() < 0.6 else "0123456789"
        length = rng.randint(5, min(9, len(alpha)))
        start = rng.randint(0, len(alpha) - length)
        seq = alpha[start : start + length]
        if rng.random() < 0.5:
            seq = seq[::-1]
        return seq + rng.choice(("", "!", "@1", str(rng.randint(10, 999))))
    ch = rng.choice("abcdefghijklmnopqrstuvwxyz0123456789")
    rep = ch * rng.randint(4, 8)
    tail = rng.choice("1234567890!@#") * rng.randint(1, 4)
    return rep + tail


def _gen_word_word_or_short_rand(rng: random.Random) -> str:
    if rng.random() < 0.55:
        w1 = rng.choice(DICEWARE_WORDS)
        w2 = rng.choice(DICEWARE_WORDS)
        if rng.random() < 0.4:
            w1 = _cap_first(w1)
        sep = rng.choice(("", "-", "_", "."))
        digits = "".join(rng.choice("0123456789") for _ in range(rng.randint(1, 4)))
        return f"{w1}{sep}{w2}{digits}"
    length = rng.randint(6, 10)
    return "".join(rng.choice(_LOWER_DIGITS) for _ in range(length))


def _gen_medium_random(rng: random.Random) -> str:
    length = rng.randint(10, 14)
    return "".join(rng.choice(_MIXED_CHARS) for _ in range(length))


def _gen_diceware_3_to_5(rng: random.Random) -> str:
    k = rng.randint(3, 5)
    words = [rng.choice(DICEWARE_WORDS) for _ in range(k)]
    sep = rng.choice(("-", "_", " ", ".", "/"))
    return sep.join(words)


def _gen_indic_long_suffix(rng: random.Random) -> str:
    # D4 counter-example: Indic word + long random suffix (8-12 random chars)
    w = rng.choice(STAND_IN_INDIC_WORDS)
    if rng.random() < 0.5:
        w = _cap_first(w)
    sep = rng.choice(("", "_", "@", "-"))
    suffix_len = rng.randint(8, 12)
    suffix = "".join(rng.choice(_MIXED_CHARS) for _ in range(suffix_len))
    return f"{w}{sep}{suffix}"


def _gen_very_strong(rng: random.Random) -> str:
    if rng.random() < 0.5:
        length = rng.randint(16, 24)
        return "".join(rng.choice(_MIXED_CHARS) for _ in range(length))
    k = rng.randint(5, 7)
    words = [rng.choice(DICEWARE_WORDS) for _ in range(k)]
    sep = rng.choice(("-", "_", " ", ".", ":"))
    return sep.join(words)


GENERATORS = (
    ("G1_common_variant", _gen_common_variants),
    ("G2_leet_common", _gen_leet_common),
    ("G3_indic_pattern", _gen_indic_pattern),
    ("G4_walk_seq_repeat", _gen_walks_sequences_repeats),
    ("G5_word_word_or_short_rand", _gen_word_word_or_short_rand),
    ("G6_medium_random_10_14", _gen_medium_random),
    ("G7_diceware_3_to_5", _gen_diceware_3_to_5),
    ("G8_indic_long_suffix", _gen_indic_long_suffix),
    ("G9_very_strong_16_24_or_5_7_words", _gen_very_strong),
)


def _scale_quotas(total_n: int) -> dict[str, int]:
    base_total = sum(_BASE_QUOTAS.values())
    scaled: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    used = 0
    for tier in _TIERS:
        exact = (_BASE_QUOTAS[tier] * total_n) / base_total
        floored = int(exact)
        scaled[tier] = floored
        used += floored
        remainders.append((exact - floored, tier))
    remainders.sort(reverse=True)
    for idx in range(total_n - used):
        scaled[remainders[idx][1]] += 1
    return scaled


def generate_sample(n: int, seed: int, out_path: Path) -> None:
    rng = random.Random(seed)
    quotas = _scale_quotas(n)
    max_attempts = 200_000

    seen: set[str] = set()
    rows_by_tier: dict[str, list[tuple[str, int, str]]] = {t: [] for t in _TIERS}
    gen_counts_by_tier: dict[str, dict[str, int]] = {t: {} for t in _TIERS}

    attempts = 0
    gen_idx = 0
    num_gens = len(GENERATORS)

    while attempts < max_attempts:
        if all(len(rows_by_tier[t]) >= quotas[t] for t in _TIERS):
            break
        gen_name, gen_fn = GENERATORS[gen_idx]
        gen_idx = (gen_idx + 1) % num_gens
        attempts += 1

        pw = gen_fn(rng)
        if not _is_valid_password(pw) or pw in seen:
            continue
        seen.add(pw)

        score = int(zxcvbn(pw)["score"])
        tier = _score_to_tier(score)
        if len(rows_by_tier[tier]) < quotas[tier]:
            rows_by_tier[tier].append((pw, score, tier))
            gen_counts_by_tier[tier][gen_name] = gen_counts_by_tier[tier].get(gen_name, 0) + 1

    all_rows: list[tuple[str, int, str]] = []
    for tier in _TIERS:
        all_rows.extend(rows_by_tier[tier])
    rng.shuffle(all_rows)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, quoting=csv.QUOTE_MINIMAL)
        writer.writerow(["password", "score", "tier"])
        writer.writerows(all_rows)

    print(f"Wrote {len(all_rows)} rows to {out_path} in {attempts} attempts (seed={seed}).")
    print("Per-tier counts (actual / quota):")
    for tier in _TIERS:
        actual = len(rows_by_tier[tier])
        quota = quotas[tier]
        shortfall = max(0, quota - actual)
        print(f"  {tier:11s}: {actual} / {quota} (shortfall={shortfall})")
        if shortfall > 0:
            contrib = ", ".join(
                f"{g}={c}" for g, c in sorted(gen_counts_by_tier[tier].items())
            )
            print(f"    contributors: {contrib or 'none'}")
    print("\nFirst 5 rows per tier:")
    for tier in _TIERS:
        print(f"  [{tier}]")
        for row in rows_by_tier[tier][:5]:
            print(f"    {row}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate stand-in password sample (dev only).")
    parser.add_argument("--n", type=int, default=10000, help="Target sample size (default: 10000).")
    parser.add_argument("--seed", type=int, default=7, help="PRNG seed (default: 7).")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/processed/standin_10k.csv"),
        help="Output CSV path (default: data/processed/standin_10k.csv).",
    )
    args = parser.parse_args()
    generate_sample(args.n, args.seed, args.out)


if __name__ == "__main__":
    main()
