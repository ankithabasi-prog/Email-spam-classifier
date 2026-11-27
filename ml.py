"""NLP preprocessing, training, prediction, explanation, link and sender analysis."""
import re
from urllib.parse import urlparse

import joblib
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

STOP = set(ENGLISH_STOP_WORDS)
URL_RE = re.compile(r'(?:https?://|www\.)[^\s<>"\')]+', re.I)


# ---------- NLP text processing ----------
def stem(w):
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def clean(text):
    """lowercase -> mask urls/money/numbers -> tokenize -> remove stopwords -> normalize (light stemming)"""
    t = str(text).lower()
    t = URL_RE.sub(" urltoken ", t)
    t = re.sub(r"[$£€]", " moneysign ", t)
    t = re.sub(r"\d+", " num ", t)
    return " ".join(stem(w) for w in re.findall(r"[a-z]{2,}", t) if w not in STOP)


# ---------- Suspicious keywords ----------
PATTERNS = {
    "Urgency": r"\b(urgent|immediately|act now|expires?|last chance|final notice|within 24 hours|hurry)\b",
    "Money and prizes": r"\b(winner|won|prize|lottery|free|cash|million|bonus|credit card|loan|investment|bitcoin|crypto)\b|\$\s?\d[\d,]*",
    "Account / phishing": r"\b(verify your|confirm your|account (?:suspended|locked|needs)|password|login|security alert|bank)\b",
    "Pressure to act": r"\b(click here|click below|claim now|unsubscribe|buy now|order now|limited offer|call now)\b",
    "Too good to be true": r"\b(guaranteed|100%|risk[- ]free|no obligation|congratulations|dear (?:friend|customer))\b",
}


def find_keywords(text):
    out = []
    for cat, pat in PATTERNS.items():
        m = sorted({x.group(0).lower() for x in re.finditer(pat, text, re.I)})
        if m:
            out.append({"category": cat, "matches": m})
    letters = [c for c in text if c.isalpha()]
    caps = sum(c.isupper() for c in letters) / len(letters) if letters else 0
    style = []
    if caps > 0.35 and len(letters) > 20:
        style.append(f"{caps:.0%} of letters are capitals")
    if text.count("!") >= 3:
        style.append(f"{text.count('!')} exclamation marks")
    if style:
        out.append({"category": "Shouting style", "matches": style})
    return out


# ---------- Link analysis ----------
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "cutt.ly", "rb.gy"}
BAD_TLDS = {"xyz", "top", "click", "loan", "work", "gq", "tk", "ml", "cf", "ga", "icu", "buzz", "zip"}


def analyze_link(u):
    p = urlparse(u if u.lower().startswith("http") else "http://" + u)
    host, flags = (p.hostname or "").lower(), []
    if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host):
        flags.append("Uses a raw IP address instead of a domain")
    if host in SHORTENERS:
        flags.append("URL shortener hides the real destination")
    if host.split(".")[-1] in BAD_TLDS:
        flags.append(f"Uncommon domain ending (.{host.split('.')[-1]})")
    if host.count(".") >= 4:
        flags.append("Too many subdomains")
    if host.count("-") >= 2:
        flags.append("Many hyphens in domain")
    if "@" in u or "xn--" in host:
        flags.append("Contains @ or punycode (possible disguise)")
    if p.scheme == "http":
        flags.append("Not encrypted (http, not https)")
    if re.search(r"(login|verify|secure|account|update|confirm)", u, re.I):
        flags.append("Sensitive words in URL (login/verify/secure)")
    risk = "High" if len(flags) >= 3 else "Medium" if len(flags) >= 1 else "Low"
    return {"url": u, "host": host, "flags": flags, "risk": risk}


# ---------- Sender analysis ----------
FREE = {"gmail.com", "yahoo.com", "outlook.com", "hotmail.com", "aol.com", "mail.com"}
BRANDS = ["paypal", "amazon", "apple", "microsoft", "google", "bank", "netflix", "support", "admin"]


def analyze_sender(sender):
    sender = (sender or "").strip()
    if not sender:
        return []
    m = re.search(r"([\w.+-]+)@([\w.-]+\.\w+)", sender)
    if not m:
        return ["Not a valid email address"]
    local, dom, flags = m.group(1).lower(), m.group(2).lower(), []
    name = sender[: m.start()].lower()
    if dom.split(".")[-1] in BAD_TLDS:
        flags.append(f"Uncommon domain ending (.{dom.split('.')[-1]})")
    if sum(c.isdigit() for c in local) >= 4:
        flags.append("Many digits in the address")
    if dom.count("-") >= 2 or "xn--" in dom:
        flags.append("Suspicious domain name")
    for b in BRANDS:
        if b in name + local and b not in dom.split(".")[0]:
            flags.append(f"Claims to be '{b}' but the domain doesn't match")
            break
    if dom in FREE and any(b in name + local for b in BRANDS):
        flags.append("Business name on a free email service")
    return flags


# ---------- Model ----------
def build(algo):
    clf = MultinomialNB(alpha=0.3) if algo == "naive_bayes" else LogisticRegression(max_iter=1000, C=5)
    return Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)), ("clf", clf)])


def train(df, algo, path):
    X, y = df["text"].map(clean), df["label"].astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    pipe = build(algo).fit(Xtr, ytr)
    pred = pipe.predict(Xte)
    joblib.dump(pipe, path)
    return {
        "accuracy": round(accuracy_score(yte, pred), 4),
        "precision": round(precision_score(yte, pred, zero_division=0), 4),
        "recall": round(recall_score(yte, pred, zero_division=0), 4),
        "f1": round(f1_score(yte, pred, zero_division=0), 4),
        "cm": confusion_matrix(yte, pred, labels=[0, 1]).tolist(),
        "train_rows": len(Xtr), "test_rows": len(Xte),
    }


def explain(pipe, text, top=8):
    vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    X = vec.transform([clean(text)])
    w = (clf.feature_log_prob_[1] - clf.feature_log_prob_[0]) if hasattr(clf, "feature_log_prob_") else clf.coef_[0]
    names = vec.get_feature_names_out()
    items = [(names[i], float(X[0, i] * w[i])) for i in X.nonzero()[1]]
    items.sort(key=lambda t: -abs(t[1]))
    return [{"term": n, "weight": round(c, 3)} for n, c in items[:top]]


def predict(subject, body, sender, pipe):
    text = f"{subject} {body}"
    p = float(pipe.predict_proba([clean(text)])[0][1])
    kws, links, sflags = find_keywords(text), [analyze_link(u) for u in URL_RE.findall(text)], analyze_sender(sender)
    h = min(1.0, (sum(len(k["matches"]) for k in kws) * 0.5 + sum(len(l["flags"]) for l in links) * 0.7 + len(sflags) * 0.8) / 6)
    score = round(0.85 * p + 0.15 * h, 4)
    return {
        "label": "Spam" if score >= 0.5 else "Not Spam", "score": score,
        "details": {"ml": round(p, 4), "heuristic": round(h, 4), "keywords": kws, "links": links,
                    "sender": sflags, "explain": explain(pipe, text)},
    }


# ---------- Dataset preprocessing ----------
def normalize_df(df):
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "text" in df:
        text = df["text"]
    elif "v2" in df:
        text = df["v2"]
    else:
        text = df.get("subject", "").astype(str) + " " + df.get("message", df.get("body", "")).astype(str)
    lab = next((c for c in ("label", "category", "v1", "class", "spam") if c in df), None)
    if lab is None:
        raise ValueError("No label column found (use label / category / v1 / class).")
    m = {"spam": 1, "1": 1, "true": 1, "junk": 1, "ham": 0, "not spam": 0, "legitimate": 0, "0": 0, "false": 0}
    out = pd.DataFrame({"text": text.astype(str).str.strip(), "label": df[lab].astype(str).str.strip().str.lower().map(m)})
    out = out.dropna().drop_duplicates()
    out = out[out["text"].str.len() > 3]
    out["label"] = out["label"].astype(int)
    if out["label"].nunique() < 2:
        raise ValueError("Dataset needs both spam and not-spam rows.")
    return out.reset_index(drop=True)