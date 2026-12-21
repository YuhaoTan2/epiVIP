import numpy as np
def directed_auc(y, score, threshold):
    """Original both-orientation ROC AUC, without a dense NxN matrix.

    For intensity-ordered pairs let d=score_high-score_low. Positive scores
    are d and negative scores are -d. AUC=P(d1+d2>0)+.5*P(d1+d2=0).
    Only one per-sample float64 pair vector is held; queries are bounded.
    """
    order=np.argsort(y,kind='stable'); y=np.asarray(y)[order]; score=np.asarray(score)[order]
    # Match original subtraction comparison exactly at floating boundaries.
    starts=np.empty(len(y),dtype=np.int64)
    for i in range(len(y)):
        starts[i]=i+1+np.searchsorted(y[i+1:]-y[i],threshold,side='left')
    count=int(np.sum(len(y)-starts))
    if not count: return np.nan,0
    differences=np.empty(count,dtype=np.float64); cursor=0
    for i,start in enumerate(starts):
        size=len(y)-start
        differences[cursor:cursor+size]=score[start:]-score[i]; cursor+=size
    differences.sort(kind='quicksort')
    twice_credit=0
    for start in range(0,count,131072):
        query=-differences[start:start+131072]
        left=np.searchsorted(differences,query,side='left')
        right=np.searchsorted(differences,query,side='right')
        twice_credit+=int(np.sum(2*(count-right)+(right-left),dtype=np.int64))
    return twice_credit/(2*count*count),count
