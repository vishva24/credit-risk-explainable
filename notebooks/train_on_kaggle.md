# Train the final model on Kaggle

1. On Kaggle: **Create → New Dataset**, upload `credit-risk-explainable.zip`, name it `credit-risk-code`.
   If it already exists, upload the current code as a new version of the dataset.
2. **Create → New Notebook.** Add two inputs: the dataset `credit-risk-code` and the output of notebook 1.
   Turn **Internet on**.
3. Paste this into one cell and use **Save Version → Save & Run All**:

```python
from pathlib import Path
import os, subprocess, sys

VERSION = "v2"  # "v2" = with the availability check, "v1" = the first model, without it
name = {"v1": "credit_ebm.joblib", "v2": "credit_ebm_v2.joblib"}[VERSION]

code = next(Path("/kaggle/input").rglob("pyproject.toml")).parent
data = next(Path("/kaggle/input").rglob("applications.parquet"))
# Kaggle's input folder is read-only, so run the code from where it is instead of installing it
# interpret-core is fixed to the version v1 was trained with, so both models load on the same laptop
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "interpret-core==0.7.8"], check=True)
env = {**os.environ, "PYTHONPATH": str(code / "src")}
subprocess.run([sys.executable, "-m", "credit_risk.train", "--data", str(data),
                "--version", VERSION, "--out", f"/kaggle/working/{name}", "--no-mlflow"], check=True, env=env)

import interpret, sklearn, pandas, lightgbm
print("Install these versions on your laptop:")
print(f"pip install interpret-core=={interpret.__version__} scikit-learn=={sklearn.__version__} "
      f"pandas=={pandas.__version__} lightgbm=={lightgbm.__version__}")
```

4. When it has finished, download the files from the **Output** tab into `models/`:
   - v2: `credit_ebm_v2.joblib` and `credit_ebm_v2_availability.csv` (the availability report)
   - v1: `credit_ebm.joblib`. Do not overwrite the original v1 file; save a reproduced one under another name.
5. On your laptop, run the `pip install ...==...` line the notebook printed. A saved model only loads
   reliably with the same library versions. v1 was trained with interpret-core 0.7.8, scikit-learn 1.6.1 and
   pandas 2.3.3; if the printed versions differ, check that v1 still loads (`pytest`).
6. Log it to MLflow without retraining. For v2 the availability report is logged too, if it is next to the model:

```bash
python -m credit_risk.train --from-model models/credit_ebm_v2.joblib --register
```

7. Compare v1 and v2 on the validation weeks. The 95% ranges need `applications.parquet` (output of notebook 1) in
   `data/`; only the rows and columns needed are loaded. Without it, only the stored metrics are shown:

```bash
python scripts/compare_versions.py
```
