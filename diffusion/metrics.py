"""Text metrics, written by hand. BLEU, ROUGE-L and Distinct-n all work on words (split on spaces)."""
import math
from collections import Counter


def ngrams(words, n):
    return [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]


def bleu(outputs, references):
    """Corpus BLEU-4 in percent. +1 smoothing for n > 1, because 4-gram matches are rare here."""
    log_sum = 0.0
    for n in range(1, 5):
        match, total = 0, 0
        for out, ref in zip(outputs, references):
            a, b = Counter(ngrams(out.split(), n)), Counter(ngrams(ref.split(), n))
            match += sum((a & b).values())
            total += sum(a.values())
        if n > 1:
            match, total = match + 1, total + 1
        if match == 0:
            return 0.0
        log_sum += math.log(match / total) / 4
    out_len = sum(len(o.split()) for o in outputs)
    ref_len = sum(len(r.split()) for r in references)
    brevity = min(1.0, math.exp(1 - ref_len / out_len))
    return 100 * brevity * math.exp(log_sum)


def rouge_l(outputs, references):
    """Average ROUGE-L F1 in percent (longest common subsequence of words)."""
    scores = []
    for out, ref in zip(outputs, references):
        a, b = out.split(), ref.split()
        row = [0] * (len(b) + 1)
        for word in a:
            prev = row[:]
            for j in range(len(b)):
                row[j + 1] = prev[j] + 1 if word == b[j] else max(prev[j + 1], row[j])
        scores.append(2 * row[-1] / max(len(a) + len(b), 1))
    return 100 * sum(scores) / len(scores)


def distinct(outputs, n):
    """Average share of different n-grams inside each output, in percent. Low means repetition."""
    scores = []
    for out in outputs:
        grams = ngrams(out.split(), n)
        if grams:
            scores.append(len(set(grams)) / len(grams))
    return 100 * sum(scores) / len(scores)
