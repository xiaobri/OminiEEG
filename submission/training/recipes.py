"""Decode the explicit training parameters carried by every adaptive recipe name."""
import re

FACTORS={'ref_short':.65,'ref_long':1.35,'ref_longer':1.85,'ref_half':.45,'ref_double':2.25}


def ref_epochs(method,original):
    if method in FACTORS:return max(1,round(original*FACTORS[method]))
    match=re.fullmatch(r'ref_e([1-9][0-9]?)',method)
    if not match:raise ValueError(f'Unknown reference training duration {method}')
    return int(match.group(1))


def scales(method):
    if '__' not in method:return 1.,1.
    match=re.fullmatch(r'[a-z0-9_]+__lr([0-9]{2,3})_ep([0-9]{2,3})',method)
    if not match:raise ValueError(f'Invalid adaptive training recipe {method}')
    return int(match.group(1))/100,int(match.group(2))/100
