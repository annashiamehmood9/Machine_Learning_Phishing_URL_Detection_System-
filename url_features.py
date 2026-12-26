"""
url_features.py
Turns a raw URL string into numbers that a model can learn from.
The scheme (http/https) and a leading "www." are removed first, because in the
PhiUSIIL data every legitimate URL starts with "https://www." and the model would
otherwise learn that shortcut instead of real phishing patterns.
"""
import math
import re
from collections import Counter
from urllib.parse import urlsplit

SUSPICIOUS_WORDS = ["login", "signin", "verify", "account", "update", "secure",
                    "bank", "confirm", "password", "wallet", "webscr", "paypal",
                    "free", "bonus", "lucky", "support", "unlock", "billing"]
FREE_HOSTS = ["000webhostapp", "firebaseapp", "weebly", "wixsite", "blogspot",
              "github.io", "glitch.me", "netlify", "herokuapp", "web.app",
              "ngrok", "sites.google", "duckdns", "repl.co", "vercel.app"]
TWO_PART_SUFFIXES = {"co.uk", "com.pk", "edu.pk", "gov.pk", "org.pk", "com.au",
                     "co.in", "co.jp", "com.br", "ac.uk", "org.uk", "co.za"}

FEATURE_NAMES = [
    "url_len", "host_len", "path_len", "query_len", "n_dots_host", "n_subdomains",
    "n_hyphens", "n_hyphens_host", "n_digits", "digit_ratio", "digits_in_host",
    "letter_ratio", "n_special", "special_ratio", "n_slashes", "has_query",
    "has_at", "has_ip", "has_port", "tld_len", "host_entropy", "longest_token",
    "vowel_ratio_host", "max_consonant_run", "suspicious_words", "free_host",
    "has_punycode", "pct_encoded",
]


def normalise(url: str) -> str:
    url = url.strip().lower()
    url = re.sub(r"^[a-z]+://", "", url)
    url = re.sub(r"^www\d?\.", "", url)
    return url.rstrip("/")


def split_parts(clean: str):
    parts = urlsplit("http://" + clean)
    host = parts.hostname or ""
    return host, parts.path or "", parts.query or "", parts.port


def registered_domain(url: str) -> str:
    host, _, _, _ = split_parts(normalise(url))
    labels = host.split(".")
    if len(labels) >= 3 and ".".join(labels[-2:]) in TWO_PART_SUFFIXES:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


def entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    n = len(text)
    return -sum(c / n * math.log2(c / n) for c in counts.values())


def extract(url: str) -> list:
    clean = normalise(url)
    host, path, query, port = split_parts(clean)
    n = max(len(clean), 1)
    labels = host.split(".") if host else []
    is_ip = bool(re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host))
    digits = sum(ch.isdigit() for ch in clean)
    letters = sum(ch.isalpha() for ch in clean)
    special = sum(ch in "=?&%@_~!*$+," for ch in clean)
    tokens = re.split(r"[./\-_?=&]", clean)
    host_letters = [ch for ch in host if ch.isalpha()]
    vowels = sum(ch in "aeiou" for ch in host_letters)
    runs = re.findall(r"[bcdfghjklmnpqrstvwxyz]+", host)
    tld = labels[-1] if labels and not is_ip else ""
    return [
        len(clean), len(host), len(path), len(query),
        host.count("."), max(len(labels) - 2, 0),
        clean.count("-"), host.count("-"), digits, digits / n,
        sum(ch.isdigit() for ch in host), letters / n, special, special / n,
        clean.count("/"), int(bool(query)), int("@" in clean), int(is_ip),
        int(port is not None), len(tld), entropy(host),
        max((len(t) for t in tokens), default=0),
        vowels / max(len(host_letters), 1),
        max((len(r) for r in runs), default=0),
        sum(w in clean for w in SUSPICIOUS_WORDS),
        int(any(f in host for f in FREE_HOSTS)),
        int("xn--" in host), clean.count("%"),
    ]


# ---------------------------------------------------------------------------
# Iteration 2: hostname-only features.
# Every legitimate URL in PhiUSIIL is a bare homepage (no path, no query), so
# path features teach the model "has a path = phishing". Here only the host
# name is used, which also means a URL can be checked without opening it.
HOST_FEATURE_NAMES = [
    "host_len", "n_dots_host", "n_subdomains", "n_hyphens_host", "digits_in_host",
    "digit_ratio_host", "letter_ratio_host", "has_ip", "has_port", "tld_len",
    "host_entropy", "longest_label", "vowel_ratio_host", "max_consonant_run",
    "suspicious_words_host", "free_host", "has_punycode",
]


def host_of(url: str) -> str:
    host, _, _, _ = split_parts(normalise(url))
    return host


def extract_host(url: str) -> list:
    host, _, _, port = split_parts(normalise(url))
    n = max(len(host), 1)
    labels = host.split(".") if host else []
    is_ip = bool(re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host))
    letters = [ch for ch in host if ch.isalpha()]
    runs = re.findall(r"[bcdfghjklmnpqrstvwxyz]+", host)
    digits = sum(ch.isdigit() for ch in host)
    return [
        len(host), host.count("."), max(len(labels) - 2, 0), host.count("-"), digits,
        digits / n, len(letters) / n, int(is_ip), int(port is not None),
        len(labels[-1]) if labels and not is_ip else 0, entropy(host),
        max((len(l) for l in labels), default=0),
        sum(ch in "aeiou" for ch in letters) / max(len(letters), 1),
        max((len(r) for r in runs), default=0),
        sum(w in host for w in SUSPICIOUS_WORDS),
        int(any(f in host for f in FREE_HOSTS)), int("xn--" in host),
    ]
