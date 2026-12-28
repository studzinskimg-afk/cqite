"""Compiled evaluation of the existing ordered symmetric rotation product.

The pool, rotation order, half steps, angle threshold, and final NumPy
normalization agree with h4_occupation_constrained_cqite.symmetric_product.
"""
import numpy as np
from numba import njit

_plans_cache={}


@njit(cache=True)
def _rotate(state,angle,index,offsets,rows,columns,signs,diagonals,is_diagonal):
    if abs(angle)<1e-18:
        return
    if is_diagonal[index]:
        for k in range(len(state)):
            state[k] *= np.exp(angle*diagonals[index,k])
        return
    cosine,sine=np.cos(angle),np.sin(angle)
    for k in range(offsets[index],offsets[index+1]):
        i,j=rows[k],columns[k]
        first,second=state[i],state[j]
        state[i]=cosine*first+sine*signs[k]*second
        state[j]=cosine*second-sine*np.conj(signs[k])*first


@njit(cache=True)
def _product(state,angles,offsets,rows,columns,signs,diagonals,is_diagonal):
    result=state.copy()
    active=np.flatnonzero(np.abs(angles)>=1e-18)
    for n in range(len(active)-1):
        i=active[n]
        _rotate(result,.5*angles[i],i,offsets,rows,columns,signs,diagonals,is_diagonal)
    i=active[-1]
    _rotate(result,angles[i],i,offsets,rows,columns,signs,diagonals,is_diagonal)
    for n in range(len(active)-2,-1,-1):
        i=active[n]
        _rotate(result,.5*angles[i],i,offsets,rows,columns,signs,diagonals,is_diagonal)
    return result


def symmetric_product(state,angles,plans):
    state=np.asarray(state,dtype=np.complex128)
    angles=np.asarray(angles,dtype=np.float64)
    if not np.any(np.abs(angles)>=1e-18):
        return state.copy()
    key=id(plans)
    if key not in _plans_cache:
        counts=np.array([len(plan[0]) for plan in plans],dtype=np.int64)
        offsets=np.r_[0,np.cumsum(counts)]
        rows=np.concatenate([plan[0] for plan in plans]).astype(np.int64)
        columns=np.concatenate([plan[1] for plan in plans]).astype(np.int64)
        signs=np.concatenate([plan[2] for plan in plans]).astype(complex)
        diagonals=np.asarray([plan[3] for plan in plans],dtype=complex)
        is_diagonal=np.any(diagonals!=0,axis=1)
        # Retain the plans object so Python cannot reuse its id.
        _plans_cache[key]=(plans,(offsets,rows,columns,signs,diagonals,is_diagonal))
    result=_product(state,angles,*_plans_cache[key][1])
    return result/np.linalg.norm(result)
