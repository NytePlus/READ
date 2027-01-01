"""Shared BM25/web context and pure Bayesian decoding. No reference or model-specific bonus."""
import math
import re

WEIGHT=2.5
MAX_UNITS=160
UNIT=re.compile(r"[a-zA-Z0-9']+|[\u4e00-\u9fff]")


def normalize(text):
    """Same normalized casing on history, evidence, preceding segments and all candidates."""
    return " ".join(re.sub(r"[^\u4e00-\u9fffA-Za-z0-9'\s]"," ",text).lower().split()).title()


def tail(text,n):
    """Keep the last n lexical units without adding spaces to Chinese."""
    if n<=0:
        return ""
    ranges=list(UNIT.finditer(text))
    return text[ranges[-n].start():] if len(ranges)>n else text


def context(history,passage,cap=MAX_UNITS,*,top=None):
    """The last passage has the highest retrieval rank. Spend budget on evidence first."""
    if cap is not None and (not isinstance(cap,int) or cap<1):
        raise ValueError("Expected a positive context limit")
    if top is not None:
        if top<1:raise ValueError("Expected at least one passage")
        passage="\n".join(passage.splitlines()[-top:])
    h,e=normalize(history),normalize(passage)
    if cap is not None:
        e=tail(e,cap)
        h=tail(h,cap-len(UNIT.findall(e)))
    return h+"\n"+e+"\n"


def validate_checkpoint(config):
    if (config.model_type,config.hidden_size,config.num_hidden_layers,config.vocab_size)!=("qwen2",896,24,151936):
        raise ValueError("Expected a local Qwen2-0.5B base model")


def decode(segments,losses,weight=WEIGHT):
    """Minimize READ + weight × NLL across all five paths. Break ties independently of source."""
    if not math.isfinite(weight) or weight<0:
        raise ValueError("Expected a finite nonnegative weight")
    parts,trace=[],[]
    for seg,nll in zip(segments,losses,strict=True):
        texts,reads=seg["texts"],seg["reads"]
        if len(texts)!=5 or len(reads)!=5 or len(nll)!=5:
            raise ValueError("Expected five alternatives")
        if not all(math.isfinite(v) and v>=0 for v in (*reads,*nll)):
            raise ValueError("Expected finite nonnegative costs")
        costs=[r+weight*l for r,l in zip(reads,nll,strict=True)]
        j=min(range(5),key=lambda i:(costs[i],reads[i],texts[i]))
        trace.append(dict(index=j,costs=costs,reads=reads,losses=nll))
        parts.append(texts[j])
    return " ".join(filter(None,parts)),trace
