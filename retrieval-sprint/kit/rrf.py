"""Pure Python reference for one query. Input lists are ranked unique ID strings."""
def fuse(dense,lexical,self_id=None):
    scores={}
    for ranking in (dense,lexical):
        seen=set()
        for doc in ranking:
            if doc==self_id or doc in seen: continue
            seen.add(doc)
            scores[doc]=scores.get(doc,0.0)+1/(60+len(seen))
            if len(seen)==100: break
    return sorted(scores,key=lambda doc:(-scores[doc],doc))
