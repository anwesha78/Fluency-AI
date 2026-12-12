"""Rule-based disfluency removal on a verbatim word sequence.

Input: Whisper words [{"text", "start", "end", optional "p_dis", "p"}].
Output: indices of the words to keep, plus an edit log saying why each removed
word went. Edits are deletion-only: the corrector never adds or rewrites a word
except to undo a prolongation spelling ("sssso" -> "so") or a hyphenated
stutter inside one token ("b-b-but" -> "but"). That is what makes it safe: it
cannot change meaning by paraphrasing.

Unambiguous patterns (um/uh, "b-b-but", "I I I", a phrase said twice) are always
removed. Ambiguous ones ("like", "you know", a legitimate "had had", a short
real word that is also a prefix of the next word) are removed only when the
acoustic detector flags that stretch of audio as disfluent.
"""

import re

HARD_FILLERS = {"um", "umm", "uh", "uhh", "uhm", "er", "erm", "ah", "ahh", "eh", "hmm", "mm", "mmm"}
SOFT_FILLERS = [("you", "know"), ("i", "mean"), ("like",), ("well",)]
LEGIT_DOUBLES = {"had", "that", "is", "do", "very", "no", "so"}
# Real short words: a token in this list is not treated as a part-word fragment
# unless it carries a stutter hyphen or the detector flags it.
SHORT_WORDS = set("""a i an am as at be by do go he hi if in is it me my no of oh on or ok so to up us we
ye yo all and any are ask big but can day did dog eat end far few for fun get got had has her him his how
its let lot man may new nor not now off old one our out own put ran red run sat saw say see set she sit six
ten the too two use was way who why yes yet you""".split())
TYPE_FOR = {"filler": "Interjection", "part_word": "SoundRep", "word_rep": "WordRep",
            "phrase_rep": "WordRep", "prolongation": "Prolongation"}
NON_STUTTER_PREFIXES = {"re", "co", "pre", "non", "un", "de", "ex", "self", "anti", "multi", "semi",
                        "sub", "inter", "over", "under", "out", "post", "mid", "well", "so", "e", "x", "t"}


def norm(text):
    t = text.lower().strip()
    t = re.sub(r"^[^\w']+|[^\w'-]+$", "", t)  # outer punctuation, keep a trailing hyphen
    return t.replace("’", "'")


def collapse_hyphen_stutter(token):
    """'b-b-but' -> 'but', 'I-I-I' -> 'I'; leaves 'well-known' or 're-read' alone."""
    core = re.sub(r"[^\w'-]", "", token)
    parts = [p for p in core.split("-") if p]
    if len(parts) < 2:
        return token
    last = parts[-1].lower()
    early = [p.lower() for p in parts[:-1]]
    stutter = all(last.startswith(p) for p in early) and (
        len(parts) >= 3 or early[0] not in NON_STUTTER_PREFIXES)
    if not stutter:
        return token
    lead = re.match(r"^\W*", token).group(0)
    trail = re.search(r"[^\w'-]*$", token).group(0)
    return lead + parts[-1] + trail


def collapse_prolongation(token, vocab=None):
    """Letter runs of 3+ are a spelled-out prolongation: 'sssso' -> 'so', 'sooo' -> 'so'.
    Prefer the 2-letter run when that gives a known word ('tooo' -> 'too')."""
    if not re.search(r"([a-zA-Z])\1\1", token):
        return token
    one = re.sub(r"([a-zA-Z])\1{2,}", r"\1", token)
    two = re.sub(r"([a-zA-Z])\1{2,}", r"\1\1", token)
    if vocab and norm(two) in vocab and norm(one) not in vocab:
        return two
    return one


def split_joined(words):
    """Split tokens Whisper glued across an ellipsis or dash ("you...can", "go—go") so
    repetitions around them are visible (found on real speech: "Can you...can you").
    Timestamps are shared out in proportion to length."""
    out = []
    for w in words:
        parts = [p for p in re.split(r"(?<=\w)(?:\.\.\.|\u2026|\u2014|--)(?=\w)", w["text"]) if p]
        if len(parts) == 1:
            out.append(w)
            continue
        span, total = w["end"] - w["start"], sum(len(p) for p in parts)
        t = w["start"]
        for i, p in enumerate(parts):
            d = span * len(p) / total
            out.append({**w, "text": p + ("," if i < len(parts) - 1 else ""), "start": t, "end": t + d})
            t += d
    return out


def correct(words, threshold=0.5, use_detector=True, vocab=None):
    """-> {"keep": [idx], "edits": [{idx, text, rule}], "text": corrected, "tokens": [...]}

    Indices refer to split_joined(words), returned as "words"."""
    words = split_joined(words)
    tokens = [collapse_prolongation(collapse_hyphen_stutter(w["text"]), vocab) for w in words]
    changed = {i: ("prolongation" if re.search(r"([a-zA-Z])\1\1", w["text"]) else "part_word")
               for i, (w, t) in enumerate(zip(words, tokens)) if t != w["text"]}
    n = [norm(t).rstrip("-") for t in tokens]

    def flagged(i, kind=None):
        if not use_detector or "p_dis" not in words[i]:
            return False
        if words[i]["p_dis"] < threshold:
            return False
        return kind is None or words[i]["p"].get(kind, 0) >= 0.15

    drop = {}
    # 1. fillers
    for i, t in enumerate(n):
        if t in HARD_FILLERS or re.fullmatch(r"u+h+m*|u+m+|h+m+|e+r+m*|a+h+", t or "x"):
            drop[i] = "filler"
    for pat in SOFT_FILLERS:
        k = len(pat)
        for i in range(len(n) - k + 1):
            if tuple(n[i:i + k]) == pat and any(flagged(j, "Interjection") for j in range(i, i + k)):
                for j in range(i, i + k):
                    drop[j] = "filler"
    live = [i for i in range(len(n)) if i not in drop and n[i]]

    # 2. part-word repetitions: a fragment that is a strict prefix of the next word
    # Right to left against the next *kept* word, so chains ("p p park") all go.
    nxt_i = live[-1] if live else None
    for a in reversed(live[:-1]):
        frag, nxt = n[a], n[nxt_i]
        if not frag or len(frag) >= len(nxt) or not nxt.startswith(frag):
            nxt_i = a
            continue
        hyphen = tokens[a].rstrip(",.;:!?").endswith("-")
        # A real short word ("a", "in") is a fragment only with acoustic evidence of a
        # sound repetition; the detector's ~1 s resolution alone is not enough.
        real = frag in SHORT_WORDS or len(frag) > 3
        if hyphen or not real or (flagged(a, "SoundRep") and frag not in {"a", "an", "i"}):
            drop[a] = "part_word"
        else:
            nxt_i = a
    live = [i for i in live if i not in drop]

    # 3. phrase repetitions (2-4 words said twice in a row): drop the first copy
    changed_any = True
    while changed_any:
        changed_any = False
        for k in (4, 3, 2):
            for p in range(len(live) - 2 * k + 1):
                first = [n[i] for i in live[p:p + k]]
                if first == [n[i] for i in live[p + k:p + 2 * k]]:
                    for i in live[p:p + k]:
                        drop[i] = "phrase_rep"
                    live = [i for i in live if i not in drop]
                    changed_any = True
                    break
            if changed_any:
                break

    # 4. single-word repetitions: keep the last of a run
    run = [live[0]] if live else []
    for prev, cur in zip(live, live[1:]):
        if n[cur] == n[prev]:
            run.append(cur)
            continue
        _drop_run(run, n, drop, flagged)
        run = [cur]
    _drop_run(run, n, drop, flagged)

    keep = [i for i in range(len(words)) if i not in drop and n[i]]
    edits = [{"idx": i, "text": words[i]["text"], "rule": r} for i, r in sorted(drop.items())]
    edits += [{"idx": i, "text": words[i]["text"], "rule": r, "to": tokens[i]}
              for i, r in sorted(changed.items()) if i in keep]
    return {"keep": keep, "edits": edits, "tokens": tokens, "words": words,
            "text": detokenize([tokens[i] for i in keep])}


def _drop_run(run, n, drop, flagged):
    if len(run) < 2:
        return
    legit = len(run) == 2 and n[run[0]] in LEGIT_DOUBLES and not any(flagged(i) for i in run)
    if not legit:
        for i in run[:-1]:
            drop[i] = "word_rep"


def detokenize(tokens):
    text = " ".join(t.strip().strip("-") for t in tokens if t.strip().strip("-"))
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([,;:])(\s*[,;:.!?])+", r"\2", text)  # ", ." left by a deleted word
    text = re.sub(r"^[\s,;:.]+", "", text)
    return text[:1].upper() + text[1:] if text else text
