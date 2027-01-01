"""Offline BM25 retrieval from disjoint training text. Never index an evaluation split."""
import re
import sqlite3
from pathlib import Path

UNITS = re.compile(r"[a-z]+(?:'[a-z]+)?|[\u3400-\u9fff]|[0-9]+")


def units(text):
    return UNITS.findall(text.replace("’","'").casefold())


def terms(words):
    # Han word boundaries are unavailable in raw code-switched transcripts.
    for i,w in enumerate(words):
        if w[0].isascii():
            if w.isalpha() and len(w)>=3:
                yield w
        elif i and not words[i-1][0].isascii():
            yield words[i-1]+w


def mask(tokens):
    return {(i,*tokens[j:j+i],*tokens[j+i+1:j+4]) for j in range(len(tokens)-3) for i in range(4)}


def separate(text, inputs):
    """Avoid copying an input, even if a near copy occurs in training or on the web."""
    seq=units(text)
    chunks=mask(seq)
    a=" "+" ".join(seq)+" "
    for utterance in inputs:
        src=units(utterance)
        if not src:
            continue
        b=" "+" ".join(src)+" "
        if b in a or a in b or chunks & mask(src):
            return False
    return bool(seq)


def build(path, records):
    """Index a stream of plain text using SQLite FTS5, with no per-benchmark lexicon."""
    path=Path(path)
    if path.exists():
        raise FileExistsError(path)
    with sqlite3.connect(path) as db:
        db.execute("pragma temp_store=MEMORY")
        db.execute("create virtual table docs using fts5(bag, passage unindexed, detail=none)")
        db.execute("create virtual table vocab using fts5vocab(docs,'row')")
        def rows():
            for s in records:
                t=units(s)
                if not 5<=len(t)<=96:
                    continue
                key=" ".join(terms(t))
                if key:
                    yield key,s
        db.executemany("insert into docs values(?,?)",rows())
        db.execute("insert into docs(docs) values('optimize')")
        print("documents",db.execute("select count(*) from docs").fetchone()[0],flush=True)


class TermCorpus:
    """Search with original hypothesis only, never a fifth draft or reference."""

    def __init__(self,path):
        self.db=sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro&immutable=1",uri=True)
        self.df=dict(self.db.execute("select term,doc from vocab where doc<=3000"))

    def search(self,hyp,k=5):
        query=sorted(set(terms(units(hyp))) & self.df.keys(),key=lambda x:(self.df[x],x))[:4]
        if not query:
            return []
        # Terms are only letters and Han bigrams.
        rows=self.db.execute("select passage from docs where docs match ? order by rank,rowid limit 28",(" OR ".join(query),))
        selected=[]
        for (text,) in rows:
            if text not in selected and separate(text,[hyp]):
                selected.append(text)
                if len(selected)==k:break
        return selected
