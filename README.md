# Anatomy of Self-Attention

## Chapter 06 — From a Single Query to Scaled Dot-Product Attention

## Lab 03 — Scaling and Softmax Saturation

用合成資料驗證 $q^\top k$ 的變異數如何隨維度增加，以及除以 $\sqrt{d_k}$ 如何改變分數尺度與 Softmax 權重集中程度。Notebook 包含七組可執行實驗、互動控制、六道練習與解答，最後重算 the、robot、moves 的完整 Attention。

### 取樣與重現

| 實驗 | 設定 | 重現方式 |
|---|---|---|
| Dot products 與尺度比較 | 每個 $d_k=1,4,16,64,256,1024$ 各 50,000 次，chunk size 512 | 每個維度從 `default_rng(42)` 開始。三種 $\beta$ 重用該維度的原始分數 |
| Softmax saturation | 每維度 2,048 次、32 個 Keys、chunk size 64；每次 trial 只有一個共同的 Query | `default_rng([42, 4, d_k, num_keys])`。每個維度的三種縮放共用分數矩陣 |
| Interactive Scaling Explorer | 同上，每個維度與候選數可切換，$\beta$ 採 0.05 的步長 | 快取各 $(d_k,\mathrm{num\_keys})$ 的分數。$\beta$、門檻和 trial 索引只重新計算指標 |
| Assumption sensitivity | 每組 50,000 次，chunk size 512；分量非單位變異數、相關 Gaussian、$k=q$ | 每個設定從 `default_rng(42)` 開始。保留 raw 和縮放版本的配對 |
| Canonical attention | 3 個 token，$d_{\mathrm{model}}=4,d_k=2,d_v=3$ | 從固定的 $X,W_Q,W_K,W_V$ 重算 $S,L,A,Z$ |

單位變異數結論依賴零平均、單位變異數與 $2d_k$ 個分量彼此獨立。Gaussian 是模擬分布。標準縮放後的真實模型 logits 可能有其他變異數，Softmax 仍可能集中。數值函式採 float64，支援有限且未遮罩的輸入。

### 本機執行

用 Python 3.12 建立環境。在本專案根目錄執行：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

在 Jupyter 介面開啟 [Notebook](notebooks/lab03-scaling-and-softmax-saturation.ipynb) 後選擇 **Run All**，或用以下指令將執行結果寫到暫存資料夾：

```bash
python - <<'PY'
import os
from pathlib import Path
import tempfile

import nbformat
from jupyter_client import KernelManager
from nbclient import NotebookClient

source = Path("notebooks/lab03-scaling-and-softmax-saturation.ipynb")
notebook = nbformat.read(source, as_version=4)
nbformat.validate(notebook)
with tempfile.TemporaryDirectory(prefix="lab03-kernel-") as work:
    kernel = KernelManager(kernel_name="python3", transport="ipc", ip=str(Path(work) / "kernel"))
    client = NotebookClient(notebook, km=kernel, timeout=180,
                            resources={"metadata": {"path": work}})
    try:
        client.execute(env=dict(os.environ, MPLBACKEND="Agg"))
    finally:
        if kernel.has_kernel:
            kernel.shutdown_kernel(now=True)
nbformat.validate(notebook)
output = Path(tempfile.mkdtemp(prefix="lab03-executed-")) / source.name
nbformat.write(notebook, output)
print(f"Executed notebook: {output}")
PY
```

以 Matplotlib 重建六張 PNG，再執行測試：

```bash
python scripts/generate_ch06_figures.py
python -m unittest discover -s tests -v
```

需要另外重建 CSV 時，在 Notebook 執行完七組實驗後呼叫 `write_monte_carlo_results("lab03-monte-carlo-results.csv")`。輸出位置取決於 Notebook 的工作目錄。

### 交付與整合

- [Monte Carlo 結果 CSV](reports/lab03-monte-carlo-results.csv) 保留全部主實驗條件與統計量。
- [驗證報告](reports/lab03-validation-report.md) 記錄數值誤差、實際測試與環境。
- [Obsidian 整合檔](integration/lab03-obsidian-integration.md) 含 Lab 03 入口、GitHub 與 Google Colab 入口，以及六張圖的對照位置。

Notebook 可獨立執行，資料和數值函式都在儲存格中。即使互動前端不可用，也可使用靜態輸出或直接改動靜態儲存格參數。Locally executed and designed for Google Colab compatibility; actual Colab execution has not been verified.
