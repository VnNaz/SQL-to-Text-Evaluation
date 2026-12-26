"""Sentence BLEU-4 (exponential smoothing, effective order) and ROUGE.
Unicode word/number tokenization, casefold, no stemming. Scores in [0,1].
"""
from collections import Counter
from math import exp, log
import re
import unicodedata


def tokens(text):
    return re.findall(r'[^\W_]+', unicodedata.normalize('NFC', text).casefold(), re.UNICODE)


def ngrams(xs, n):
    return Counter(tuple(xs[i:i+n]) for i in range(len(xs)-n+1))


def overlap(a, b):
    return sum((a & b).values())


def bleu4(candidate, reference):
    a,b=tokens(candidate),tokens(reference)
    if not a or not b or not overlap(ngrams(a,1),ngrams(b,1)):
        return 0.0
    logs=[]; smooth=1
    for n in range(1,min(4,len(a))+1):
        an,bn=ngrams(a,n),ngrams(b,n)
        m=overlap(an,bn); total=sum(an.values())
        if m==0:
            smooth*=2; p=1/(smooth*total)
        else: p=m/total
        logs.append(log(p))
    bp=exp(min(0,1-len(b)/len(a)))
    return bp*exp(sum(logs)/len(logs))


def f1(m, a, b):
    return 2*m/(a+b) if a+b else 0.0


def lcs(a,b):
    dp=[0]*(len(b)+1)
    for x in a:
        prev=0
        for j,y in enumerate(b,1):
            old=dp[j]
            dp[j]=prev+1 if x==y else max(dp[j],dp[j-1])
            prev=old
    return dp[-1]


def lexical_scores(candidate,reference):
    a,b=tokens(candidate),tokens(reference)
    result={'bleu4':bleu4(candidate,reference)}
    for n in (1,2):
        an,bn=ngrams(a,n),ngrams(b,n)
        result[f'rouge{n}_f1']=f1(overlap(an,bn),sum(an.values()),sum(bn.values()))
    result['rougeL_f1']=f1(lcs(a,b),len(a),len(b))
    return result
