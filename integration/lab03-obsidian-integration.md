## Code Lab — Lab 03: Scaling and Softmax Saturation

以 Monte Carlo 模擬驗證 Query–Key 內積的變異數如何隨 $d_k$ 增加。重用同一批原始分數比較三種縮放方式，觀察 Softmax 權重、normalized entropy 與 saturation rate。最後以 the、robot、moves 驗算單一 Query、矩陣與批次 Attention。

### Learning Objectives

- 比較 $S$、$S/\sqrt{d_k}$ 和 $S/d_k$ 的理論與樣本變異數。
- 透過共享 Query 的多 Key 實驗，量化權重集中程度並觀察門檻的影響。
- 改變 component variance 與 Query–Key 相關性，檢驗獨立、零平均、單位變異數假設。
- 對照單一 Query 與完整矩陣的 Attention 輸出。

### Environment and Access

使用 CPU、Python 3、NumPy、Matplotlib 與 ipywidgets。可在 Jupyter 開啟 `notebooks/lab03-scaling-and-softmax-saturation.ipynb` 並依序執行。Notebook 格式與本機完整執行均已驗證。Colab 實際執行尚待驗證。

儲存庫為私人。開啟 GitHub 原始碼需有讀取權限。在 Colab 開啟時，請以有權限的 GitHub 帳號授權。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZIRUL-0902/anatomy-of-self-attention-ch06/blob/main/notebooks/lab03-scaling-and-softmax-saturation.ipynb)

[View Source on GitHub](https://github.com/ZIRUL-0902/anatomy-of-self-attention-ch06/blob/main/notebooks/lab03-scaling-and-softmax-saturation.ipynb)

## Chapter 06 Visual Asset Manifest

將 `assets/figures/ch06/` 的六張圖複製到 Chapter 06 使用的 Obsidian 附件目錄。依照下表替換各節對應的既有圖位，保留圖號。Wikilink 以下列檔名解析。

| 圖號 | 目標小節 | 檔名 |
|---|---|---|
| Figure 6-2 | 6.4.5 | `ch06-02-same-mean-different-variance.png` |
| Figure 6-3 | 6.5.2 | `ch06-03-dot-product-variance-scaling.png` |
| Figure 6-4 | 6.6.3 | `ch06-04-softmax-saturation.png` |
| Figure 6-5 | 6.7.3 | `ch06-05-scores-to-attention-weights.png` |
| Figure 6-6 | 6.8.3 | `ch06-06-single-query-weighted-aggregation.png` |
| Figure 6-7 | 6.10.3 | `ch06-07-attention-weight-heatmap.png` |

### Figure 6-2 · 6.4.5

![[ch06-02-same-mean-different-variance.png]]

*Figure 6-2. 兩個離散分布的平均皆為 0。等機率取 $\pm1$ 時變異數為 1，取 $\pm3$ 時變異數為 9。*

### Figure 6-3 · 6.5.2

![[ch06-03-dot-product-variance-scaling.png]]

*Figure 6-3. 在分量獨立、零平均且單位變異數的條件下，未縮放、平方根縮放與維度縮放的理論變異數依序為 $d_k$、$1$、$1/d_k$。*

### Figure 6-4 · 6.6.3

![[ch06-04-softmax-saturation.png]]

*Figure 6-4. 將固定分數 $[0,1,2]$ 乘上 $c$ 後取 Softmax。$c=0$ 時權重均勻分配，$c$ 增加時權重逐漸集中在最高分的候選。*

### Figure 6-5 · 6.7.3

![[ch06-05-scores-to-attention-weights.png]]

*Figure 6-5. Query 位置 2（robot）的原始分數除以 $\sqrt{2}$，再沿來源位置做 Softmax，所得權重總和為 1。*

### Figure 6-6 · 6.8.3

![[ch06-06-single-query-weighted-aggregation.png]]

*Figure 6-6. 各來源 Value 向量乘上對應權重。把三個加權向量相加，即得 robot 對應的輸出向量 $z_2$。*

### Figure 6-7 · 6.10.3

![[ch06-07-attention-weight-heatmap.png]]

*Figure 6-7. 橫列為 Query，直欄為 Key／Value 來源。每橫列權重總和約為 1。色階固定為 0–1，藍框對應 Query 位置 2。*
