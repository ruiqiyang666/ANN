from v7 import *
from sklearn.model_selection import LeaveOneGroupOut
def cut(b,mask):
    a,s,r=b
    return a[mask].reset_index(drop=True),s[mask],r[mask].reset_index(drop=True)

