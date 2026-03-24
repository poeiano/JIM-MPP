# JIM-MPP

A PyTorch Geometric implementation for molecular property prediction with a dual-path architecture: a message-passing GNN over molecular graphs fused with a complementary c_vec path derived from fingerprint/embedding similarities. Supports both classification (e.g., BACE, BBBP, HIV) and regression (e.g., ESOL, FreeSolv, Lipo) tasks.

## Features
- Dual-path architecture: MPNN graph encoder + c_vec similarity embeddings
- Built-in training/evaluation loops with detailed metrics
- Reproducible experiments with seed control
- Batch experiment runner from CSV for grid search/sweeps
- Caching of generated c_vec features in `load/Cache_Data/`

## Project Structure
```
JIM-MPP/
  c_vec/                 # c_vec generation and similarity mapping
  load/                  # data loading, fingerprints, BERT utils, t-SNE (optional)
  data/                  # datasets: raw/ and processed/ (PyG) folders
  main.py                # classification batch runner (from results.csv)
  main_regression.py     # regression batch runner (from re.csv)
  dual_path_model.py     # model (additional impls)
  requirements.txt
  results.csv            # example grid for classification experiments
```

## Environment Setup
- OS: Windows/Linux/macOS
- Python: 3.8–3.11 recommended

Install dependencies (prefer virtual environment):
```bash
pip install -r requirements.txt
```

Note: `rdkit` wheels vary by platform. If `pip` fails for RDKit, use conda:
```bash
conda create -n jim-mpp python=3.10 -y
conda activate jim-mpp
conda install -c conda-forge rdkit -y
pip install -r requirements.txt
```

PyTorch Geometric often requires matching CUDA/torch versions. See official install selector and install torch/torch-geometric first if needed, then the rest of requirements.

## Data
Supported example datasets are located under `data/<name>/{raw,processed}`. If `processed/` exists (e.g., `data/bbbp/processed/data.pt`), scripts will load from cache; otherwise the pipeline will process from `raw/` via `load.load_data.get_dataset` and cache to `processed/`.

Included dataset folders:
- `bace`, `bbbp`, `clintox`, `hiv` (classification)
- `esol`, `freesolv`, `lipo` (regression)

## How c_vec caching works
The scripts save and reuse precomputed c_vec features here:
```
load/Cache_Data/{name}{n}{attribute_name}{similarity_method}{threshold}.pt
```
If the file does not exist, it will be generated via `c_vec/c_map.py:catch_c_vec(...)` using the dataset and the similarity/fingerprint configuration.

## Running: Classification
`main.py` reads configurations from `results.csv` and runs any rows whose result columns are still zero.

1) Prepare `results.csv` with columns (example):
- `name`: dataset name, e.g., `bbbp`, `bace`, `hiv`
- `n`: integer (e.g., 8, 16, 32, 64)
- `threshold`: float threshold for similarity pruning (e.g., 0.3, 0.5)
- `attribute_name`: attribute used for c_vec, e.g., `fingerprint`
- `similarity_method`: e.g., `jaccard`, `cosine`, `pearson`, `manhattan_similarity`
- `testacc`, `testauc`, `tespre`, `bestauc`: initialize to 0.0 for jobs to run

2) Run:
```bash
python main.py
```
- For each configuration, the script will:
  - Generate or load c_vec cache
  - Split data (stratified) into train/test
  - Train the MPNN+fusion model
  - Evaluate with Accuracy, Precision, AUC, etc.
  - Update the same row in `results.csv` with results

Logs will show dimensions, training progress, and final metrics. A typical summary line:
```
Final Results - Test Acc: 92.5424%, Test AUC: 0.9769, Test Precision: 0.9085
```

## Running: Regression
`main_regression.py` reads from `re.csv` and updates the metrics in-place.

1) Prepare `re.csv` with columns (example):
- `name`: dataset name, e.g., `esol`, `freesolv`, `lipo`
- `n`: integer
- `threshold`: float
- `attribute_name`: typically `fingerprint`
- `similarity_method`: as above
- `mse`, `rmse`, `mae`: initialize to 0.0

2) Run:
```bash
python main_regression.py
```
- The script will generate/load c_vec, train, evaluate (MSE/RMSE/MAE), and update `re.csv`.

## Model (high level)
- Message Passing layers: custom `MPNNLayer` with learned message/update networks
- Graph pooling: `global_mean_pool`
- Fusion: concatenate pooled graph embedding with `c_vec`, feed to MLP head
- Classification head: outputs logits for 2 classes
- Regression head: outputs a scalar

Key training details:
- Optimizer: Adam, lr=1e-3
- Epochs: 100–150 by default
- Batch size: 32
- Seed control via `set_seed(42)` for reproducibility

## Reproducibility
- Scripts set seeds for Python, NumPy, and PyTorch (CPU/CUDA) and enforce deterministic cuDNN behavior.
- Data splits are fixed by `random_state=42` (classification uses stratified split).

## Troubleshooting
- Pandas FutureWarning when writing floats to `results.csv`:
  - Ensure result columns are float dtype. For example, initialize as `0.0` in CSV or cast columns to `float64` before assignment.
- PyG/CUDA install issues:
  - Install matching `torch` and `torch-geometric` versions per your CUDA driver. Use the official wheels/install selector.
- RDKit installation fails on pip:
  - Use conda-forge `rdkit` and then pip-install the remaining requirements.
- OOM on GPU/CPU:
  - Reduce batch size, hidden size, or number of layers. Lower `n` or raise `threshold` to shrink c_vec.

## Citation
If you use this repository in academic work, please consider citing it (add your citation here).

## License
Add your chosen license here (e.g., MIT).

## CSV 配置格式（批处理）

脚本通过 CSV 实现批量实验。每一行代表一个独立实验配置；多行即批处理运行多组实验。

- 运行策略：脚本会跳过已写入结果的行（结果列非 0.0），仅运行未完成的配置。
- 类型要求：为避免 Pandas FutureWarning，请将结果列初始化为浮点数 0.0（而非整数 0）。
- 额外列：当前代码只读取指定列；其他自定义列会被忽略，但可用于备注、分组、超参数标记等（如 `run_id`, `note`）。

### 分类：results.csv
必需列与含义：
- `name` (str)：数据集名，如 `bbbp`, `bace`, `hiv`, `clintox`。
  - 注意：`clintox` 为多任务数据集，如需单任务运行，请将 `name` 写为 `clintox0` 或 `clintox1`。
- `n` (int)：c_vec 相关的邻域/向量规模（例如 8/16/32/64）。
- `threshold` (float)：相似度阈值，用于邻接/裁剪。
- `attribute_name` (str)：c_vec 属性来源，如 `fingerprint`。
- `similarity_method` (str)：相似度方法，如 `jaccard`, `cosine`, `pearson`, `manhattan_similarity`。
- `testacc` (float)：测试集准确率（由脚本写回）。
- `testauc` (float)：测试集 AUC（由脚本写回）。
- `tespre` (float)：测试集精确率（由脚本写回）。
- `bestauc` (float)：训练过程中记录到的最优 AUC（由脚本写回）。

示例（两行批处理）：
```csv
name,n,threshold,attribute_name,similarity_method,testacc,testauc,tespre,bestauc
bbbp,32,0.3,fingerprint,jaccard,0.0,0.0,0.0,0.0
bace,16,0.5,fingerprint,cosine,0.0,0.0,0.0,0.0
```

可添加自定义列（代码会忽略）：
```csv
name,n,threshold,attribute_name,similarity_method,group,run_id,note,testacc,testauc,tespre,bestauc
hiv,32,0.3,fingerprint,jaccard,A,exp001,baseline,0.0,0.0,0.0,0.0
```

### 回归：re.csv
必需列与含义：
- `name` (str)：数据集名，如 `esol`, `freesolv`, `lipo`。
- `n` (int)：c_vec 相关规模。
- `threshold` (float)：相似度阈值。
- `attribute_name` (str)：如 `fingerprint`。
- `similarity_method` (str)：如 `jaccard`, `cosine`, `pearson`, `manhattan_similarity`。
- `mse` (float)：测试集 MSE（由脚本写回）。
- `rmse` (float)：测试集 RMSE（由脚本写回）。
- `mae` (float)：测试集 MAE（由脚本写回）。

示例（两行批处理）：
```csv
name,n,threshold,attribute_name,similarity_method,mse,rmse,mae
esol,32,0.3,fingerprint,jaccard,0.0,0.0,0.0
freesolv,16,0.5,fingerprint,cosine,0.0,0.0,0.0
```

可添加自定义列（代码会忽略）：
```csv
name,n,threshold,attribute_name,similarity_method,seed,tag,mse,rmse,mae
lipo,32,0.4,fingerprint,pearson,42,trial-1,0.0,0.0,0.0
```

### 批处理建议
- 将不同超参组合各写一行，保存为 CSV 后直接运行：
  - 分类：`python main.py`
  - 回归：`python main_regression.py`
- 中断后可继续运行；脚本会自动跳过已完成的行。
- 若需重复相同配置，可先把对应结果列重置为 `0.0`，或复制为新行并加备注列区分。