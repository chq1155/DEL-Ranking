# del_ranking

This repository contains code for training and evaluating machine learning models (MLP, Random Forest, LambdaRank) for ranking tasks, likely related to DNA-Encoded Libraries (DELs).

## Key Features

* **MLP Model**: `mlp_model.py`
* **Random Forest Model**: `rf_model.py`, `rf.py`
* **LambdaRank Model**: `lambdarank.py`
* **Data Handling**: `datamodules.py` (PyTorch Lightning)
* **Training Script**: `train.py`
* **Model Loading/Inference**: `load_model.ipynb`

## Installation

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/xxx/del_ranking.git](https://github.com/xxx/del_ranking.git)
    cd del_ranking
    ```

2.  **Create the Conda environment:**
    All dependencies are listed in `env.yml`.
    ```bash
    conda env create -f env.yml
    conda activate del_ranking_env 
    ```
    *(Note: Replace `del_ranking_env` with the environment name specified in your `env.yml`)*

## Usage

### Training Models

Use the `train.py` script to run training. You will need to specify the model type and data path.

**Example:**
```bash
python train.py 