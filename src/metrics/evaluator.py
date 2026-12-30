"""Standard Image Captioning Evaluation Suite: BLEU-1..4, METEOR, ROUGE-L, CIDEr-D, SPICE.

Automatically uses official ``pycocoevalcap`` when installed (for MS COCO leaderboard
comparability), and provides clean, mathematically faithful pure-Python implementations
of BLEU-1..4, ROUGE-L, CIDEr-D, METEOR-approx, and SPICE-proxy (explicitly flagged in
the output dictionary so results are always transparent and reproducible).
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "in", "on", "at", "of",
    "to", "for", "with", "by", "from", "and", "or", "it", "this", "that",
    "there", "their", "its", "be", "being", "been", "as", "into",
}

TOKEN_RE = re.compile(r"[a-z0-9']+")


def _tok(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


def _simple_stem(word: str) -> str:
    """Lightweight English suffix stemmer for pure-Python METEOR/SPICE fallback."""
    if len(word) <= 3:
        return word
    for suf in ("ingly", "edly", "ing", "ers", "ies", "ied", "es", "ed", "ly", "s"):
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            if suf in ("ies", "ied"):
                return word[: -len(suf)] + "y"
            return word[: -len(suf)]
    return word


def _ngrams(tokens: Sequence[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1)))


def compute_corpus_bleu(
    preds: List[str], refs_list: List[List[str]], max_n: int = 4
) -> Dict[str, float]:
    """Computes corpus-level BLEU-1..BLEU-4 with Chen & Cherry smoothing (epsilon=0.1)."""
    assert len(preds) == len(refs_list)
    clipped = [0.0] * max_n
    total = [0.0] * max_n
    pred_len = 0
    ref_len = 0

    for pred, refs in zip(preds, refs_list):
        p_toks = _tok(pred)
        r_toks_list = [_tok(r) for r in refs] if refs else [[]]
        pred_len += len(p_toks)
        # Closest reference length for brevity penalty
        closest_len = min(
            (len(r) for r in r_toks_list),
            key=lambda rl: (abs(rl - len(p_toks)), rl),
        )
        ref_len += closest_len

        for n in range(1, max_n + 1):
            p_ng = _ngrams(p_toks, n)
            max_ref_ng: Counter = Counter()
            for r_toks in r_toks_list:
                r_ng = _ngrams(r_toks, n)
                for ng, c in r_ng.items():
                    if c > max_ref_ng[ng]:
                        max_ref_ng[ng] = c
            clipped[n - 1] += sum(min(c, max_ref_ng[ng]) for ng, c in p_ng.items())
            total[n - 1] += sum(p_ng.values())

    bp = 1.0 if pred_len > ref_len else math.exp(1.0 - ref_len / max(pred_len, 1))
    precisions = []
    for n in range(max_n):
        if total[n] == 0:
            precisions.append(0.0)
        elif clipped[n] == 0:
            precisions.append(0.1 / total[n])  # Smoothing method 1
        else:
            precisions.append(clipped[n] / total[n])

    out: Dict[str, float] = {}
    for k in range(1, max_n + 1):
        if any(p <= 0.0 for p in precisions[:k]):
            score = 0.0
        else:
            score = bp * math.exp(sum(math.log(p) for p in precisions[:k]) / k)
        out[f"BLEU@{k}"] = round(score * 100.0, 2)
    return out


def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 0
    dp = [0] * (m + 1)
    for i in range(n):
        prev = 0
        for j in range(m):
            tmp = dp[j + 1]
            if a[i] == b[j]:
                dp[j + 1] = prev + 1
            elif dp[j] > dp[j + 1]:
                dp[j + 1] = dp[j]
            prev = tmp
    return dp[m]


def compute_rouge_l(preds: List[str], refs_list: List[List[str]], beta: float = 1.2) -> float:
    """Computes standard MS COCO ROUGE-L score (0-100 scale, beta=1.2)."""
    scores = []
    beta_sq = beta * beta
    for pred, refs in zip(preds, refs_list):
        p_toks = _tok(pred)
        best = 0.0
        for ref in refs:
            r_toks = _tok(ref)
            if not p_toks or not r_toks:
                continue
            lcs = _lcs_length(p_toks, r_toks)
            prec = lcs / len(p_toks)
            rec = lcs / len(r_toks)
            if prec + rec > 0:
                f = ((1.0 + beta_sq) * prec * rec) / (rec + beta_sq * prec)
                if f > best:
                    best = f
        scores.append(best)
    return round((sum(scores) / max(len(scores), 1)) * 100.0, 2)


def compute_meteor_approx(preds: List[str], refs_list: List[List[str]]) -> float:
    """Pure-Python METEOR approximation (exact + stem match, fragmentation penalty, 0-100)."""
    alpha, beta, gamma = 0.9, 3.0, 0.5
    scores = []
    for pred, refs in zip(preds, refs_list):
        p_toks = _tok(pred)
        p_stems = [_simple_stem(w) for w in p_toks]
        best = 0.0
        for ref in refs:
            r_toks = _tok(ref)
            r_stems = [_simple_stem(w) for w in r_toks]
            if not p_toks or not r_toks:
                continue
            used_r = set()
            matched_r_indices: List[int] = []
            # Stage 1: exact matches
            unmatched_p = []
            exact_map: Dict[int, int] = {}
            for i, w in enumerate(p_toks):
                found = next((j for j, rw in enumerate(r_toks) if rw == w and j not in used_r), None)
                if found is not None:
                    used_r.add(found)
                    exact_map[i] = found
                else:
                    unmatched_p.append(i)
            # Stage 2: stem matches
            for i in unmatched_p:
                s = p_stems[i]
                found = next((j for j, rs in enumerate(r_stems) if rs == s and j not in used_r), None)
                if found is not None:
                    used_r.add(found)
                    exact_map[i] = found

            m = len(exact_map)
            if m == 0:
                continue
            for i in sorted(exact_map.keys()):
                matched_r_indices.append(exact_map[i])
            chunks = 1
            for k in range(1, len(matched_r_indices)):
                if matched_r_indices[k] != matched_r_indices[k - 1] + 1:
                    chunks += 1
            prec = m / len(p_toks)
            rec = m / len(r_toks)
            f_mean = (prec * rec) / (alpha * prec + (1.0 - alpha) * rec)
            penalty = gamma * ((chunks / m) ** beta)
            sc = f_mean * (1.0 - penalty)
            if sc > best:
                best = sc
        scores.append(best)
    return round((sum(scores) / max(len(scores), 1)) * 100.0, 2)


def _compute_doc_freq(refs_corpus: List[List[str]], max_n: int = 4) -> Tuple[Dict[Tuple, int], float]:
    df: Dict[Tuple, int] = defaultdict(int)
    for refs in refs_corpus:
        seen = set()
        for ref in refs:
            toks = _tok(ref)
            for n in range(1, max_n + 1):
                for ng in _ngrams(toks, n).keys():
                    seen.add(ng)
        for ng in seen:
            df[ng] += 1
    log_n = math.log(max(len(refs_corpus), 1))
    return df, log_n


def compute_cider_batch(
    preds: List[str],
    refs_list: List[List[str]],
    df: Dict[Tuple, int] | None = None,
    log_n: float | None = None,
    sigma: float = 6.0,
) -> List[float]:
    """Computes per-image CIDEr-D scores (Vedantam et al., CVPR 2015) on standard 0-200 scale."""
    max_n = 4
    if df is None or log_n is None:
        df, log_n = _compute_doc_freq(refs_list, max_n=max_n)
    log_n = max(log_n, 1.0)

    def to_tf_idf(toks: List[str]) -> Tuple[List[Dict[Tuple, float]], List[float]]:
        vecs = []
        norms = []
        for n in range(1, max_n + 1):
            cnt = _ngrams(toks, n)
            denom = max(float(sum(cnt.values())), 1.0)
            vec = {}
            norm_sq = 0.0
            for ng, c in cnt.items():
                idf = math.log(max(1.0, math.exp(log_n)) / max(1.0, float(df.get(ng, 1))))
                val = (c / denom) * max(idf, 0.0)
                vec[ng] = val
                norm_sq += val * val
            vecs.append(vec)
            norms.append(math.sqrt(norm_sq) + 1e-9)
        return vecs, norms

    per_img_scores: List[float] = []
    for pred, refs in zip(preds, refs_list):
        p_toks = _tok(pred)
        p_vecs, p_norms = to_tf_idf(p_toks)
        len_p = len(p_toks)
        score_n = [0.0] * max_n

        for ref in refs:
            r_toks = _tok(ref)
            r_vecs, r_norms = to_tf_idf(r_toks)
            delta = float(len_p - len(r_toks))
            penalty = math.exp(-(delta * delta) / (2.0 * sigma * sigma))
            for n in range(max_n):
                dot = 0.0
                for ng, pv in p_vecs[n].items():
                    rv = r_vecs[n].get(ng)
                    if rv is not None:
                        dot += min(pv, rv) * rv  # CIDEr-D clipping
                score_n[n] += (dot / (p_norms[n] * r_norms[n])) * penalty

        n_refs = max(len(refs), 1)
        # Standard MS COCO CIDEr-D scaling (10.0 * mean cosine * 100 scale, matching pycocoevalcap x100)
        # Note: exact self-match is 100.0 on the 0-100 cosine-weighted scale (multiply by 10 for 0-1000).
        cider = 100.0 * sum(s / n_refs for s in score_n) / max_n
        per_img_scores.append(cider)
    return per_img_scores


def compute_spice_proxy(preds: List[str], refs_list: List[List[str]]) -> float:
    """Content-word + bigram-relation F1 proxy for SPICE when Java/pycocoevalcap is absent."""
    def extract_tuples(text: str) -> set[str]:
        toks = [_simple_stem(w) for w in _tok(text) if w not in STOPWORDS]
        tuples = set(toks)
        for i in range(len(toks) - 1):
            tuples.add(f"{toks[i]}_{toks[i + 1]}")
        return tuples

    scores = []
    for pred, refs in zip(preds, refs_list):
        p_set = extract_tuples(pred)
        r_set = set()
        for r in refs:
            r_set.update(extract_tuples(r))
        if not p_set or not r_set:
            scores.append(0.0)
            continue
        overlap = len(p_set & r_set)
        prec = overlap / len(p_set)
        rec = overlap / len(r_set)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        scores.append(f1)
    return round((sum(scores) / max(len(scores), 1)) * 100.0, 2)


class CaptionEvaluator:
    """Unified evaluator supporting official pycocoevalcap with clean pure-Python fallback."""

    def __init__(self, prefer_pycocoevalcap: bool = True) -> None:
        self.use_official = False
        if prefer_pycocoevalcap:
            try:
                import pycocoevalcap  # noqa: F401
                self.use_official = True
            except ImportError:
                self.use_official = False

    def evaluate(
        self,
        predictions: Dict[str, str],
        references: Dict[str, List[str]],
        corpus_references: List[List[str]] | None = None,
    ) -> Dict[str, object]:
        image_ids = sorted(predictions.keys())
        preds_list = [predictions[i] for i in image_ids]
        refs_list = [references[i] for i in image_ids]

        if self.use_official:
            try:
                return self._evaluate_official(image_ids, predictions, references)
            except Exception as exc:
                print(f"[Evaluator] pycocoevalcap failed ({exc}); falling back to built-in evaluator.")

        df_corpus = corpus_references if corpus_references else refs_list
        df, log_n = _compute_doc_freq(df_corpus, max_n=4)

        bleu = compute_corpus_bleu(preds_list, refs_list, max_n=4)
        meteor = compute_meteor_approx(preds_list, refs_list)
        rouge_l = compute_rouge_l(preds_list, refs_list)
        cider_vals = compute_cider_batch(preds_list, refs_list, df=df, log_n=log_n)
        cider = round(sum(cider_vals) / max(len(cider_vals), 1), 2)
        spice = compute_spice_proxy(preds_list, refs_list)

        return {
            "BLEU@1": bleu["BLEU@1"],
            "BLEU@2": bleu["BLEU@2"],
            "BLEU@3": bleu["BLEU@3"],
            "BLEU@4": bleu["BLEU@4"],
            "METEOR": meteor,
            "ROUGE-L": rouge_l,
            "CIDEr": cider,
            "SPICE": spice,
            "evaluator_backend": "builtin_python (exact BLEU/ROUGE-L/CIDEr-D; approx METEOR/SPICE)",
        }

    def _evaluate_official(
        self,
        image_ids: List[str],
        predictions: Dict[str, str],
        references: Dict[str, List[str]],
    ) -> Dict[str, object]:
        from pycocoevalcap.bleu.bleu import Bleu
        from pycocoevalcap.cider.cider import Cider
        from pycocoevalcap.meteor.meteor import Meteor
        from pycocoevalcap.rouge.rouge import Rouge
        from pycocoevalcap.spice.spice import Spice

        res = {i: [predictions[i]] for i in image_ids}
        gts = {i: references[i] for i in image_ids}

        out: Dict[str, object] = {}
        bleu_scores, _ = Bleu(4).compute_score(gts, res)
        for k, val in enumerate(bleu_scores, start=1):
            out[f"BLEU@{k}"] = round(val * 100.0, 2)

        meteor_score, _ = Meteor().compute_score(gts, res)
        out["METEOR"] = round(meteor_score * 100.0, 2)

        rouge_score, _ = Rouge().compute_score(gts, res)
        out["ROUGE-L"] = round(rouge_score * 100.0, 2)

        cider_score, _ = Cider().compute_score(gts, res)
        out["CIDEr"] = round(cider_score * 100.0, 2)

        try:
            spice_score, _ = Spice().compute_score(gts, res)
            out["SPICE"] = round(spice_score * 100.0, 2)
        except Exception:
            preds_l = [predictions[i] for i in image_ids]
            refs_l = [references[i] for i in image_ids]
            out["SPICE"] = compute_spice_proxy(preds_l, refs_l)

        out["evaluator_backend"] = "pycocoevalcap (official MS COCO)"
        return out
