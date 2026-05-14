import yfinance as yf
import pandas as pd
import numpy as np
import pygad

# 1. 取得台股數據 (以台積電 2330 為例)
def get_data(symbol="2330.TW"):
    df = yf.download(symbol, start="2023-01-01", end="2025-12-31")
    df['Returns'] = df['Close'].pct_change()
    return df.dropna()

data = get_data()

# 2. 定義適應度函數 (Fitness Function)
# GA 會嘗試找出讓累積收益率 (Total Return) 最高的技術參數
def fitness_func(ga_instance, solution, solution_idx):
    # solution 包含 GA 嘗試的參數：[短均線週期, 長均線週期, 買入閾值]
    ma_short_period = int(solution[0])
    ma_long_period = int(solution[1])
    
    if ma_short_period >= ma_long_period:
        return -100 # 懲罰不合理的參數組合

    df = data.copy()
    df['MA_S'] = df['Close'].rolling(window=ma_short_period).mean()
    df['MA_L'] = df['Close'].rolling(window=ma_long_period).mean()
    
    # 簡易決策邏輯 (RL Agent 的 Policy 雛形)
    # 當短均線突破長均線時買入 (1)，否則持有或賣出 (0)
    df['Signal'] = np.where(df['MA_S'] > df['MA_L'], 1, 0)
    df['Strategy_Return'] = df['Signal'].shift(1) * df['Returns']
    
    total_return = (1 + df['Strategy_Return']).prod() - 1
    return total_return

# 3. 配置遺傳演算法
ga_instance = pygad.GA(
    num_generations=50,       # 繁衍代數
    num_parents_mating=5,     # 父母數量
    fitness_func=fitness_func,
    sol_per_pop=20,           # 每代種群數量
    num_genes=2,              # 優化兩個參數：短均線與長均線
    gene_space=[range(5, 21), range(20, 100)], # 參數範圍
    mutation_percent_genes=10
)

# 4. 執行優化
print("開始尋找台股最佳化交易參數...")
ga_instance.run()

# 5. 輸出結果
solution, solution_fitness, _ = ga_instance.best_solution()
print(f"最佳參數: 短均線={int(solution[0])}, 長均線={int(solution[1])}")
print(f"預期最高獲利率: {solution_fitness:.2%}")

# 繪製進化曲線
ga_instance.plot_fitness(title="GA 優化獲利率進程")