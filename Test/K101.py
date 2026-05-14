# -*- coding: utf-8 -*-
"""
Created on Fri Jan 28 10:06:06 2022

@author: david
"""
#import numpy as np
import numpy_financial as npf

def sta001(k,nyear,xd):
    d2=npf.fv(k,nyear,-xd,-xd);
    d2=round(d2)
    return d2

d40=1.4*40
print("d40,40 x1.4=",d40)
d=sta001(0.05,40-1,1.4);
print("01 保守投資模式 : ",d,round(d/d40))

d2=sta001(0.20,40-1,1.4);
print("02 激進投資模式 : ",d2,round(d2/d40))

dk=round(d2/d)
print("dk, 兩者差異(xx倍) :",dk)