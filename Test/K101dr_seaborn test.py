# -*- coding: utf-8 -*-
"""
Created on Fri Jan 28 10:53:39 2022

@author: david
"""
import numpy as np
import pandas as pd
import seaborn as sns
df = DataSource('financial_statement_CN_STOCK_A').read(start_date='2017-01-01',end_date='2019-01-02')
#刪除Na值，否則後續繪圖會報錯，在進行數據挖掘時，數據清洗也同樣十分重要
df = df.dropna()
df.head()