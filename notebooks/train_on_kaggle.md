# Train the final model on Kaggle

1. On Kaggle: **Create → New Dataset**, upload `credit-risk-explainable.zip`, name it `credit-risk-code`.
2. **Create → New Notebook.** Add two inputs: the dataset `credit-risk-code` and the output of notebook 1.
   Turn **Internet on**.
3. Paste this into one cell and use **Save Version → Save & Run All**:

```python
from pathlib import Path
import os, subprocess, sys

code = next(Path("/kaggle/input").rglob("pyproject.toml")).parent
data = next(Path("/kaggle/input").rglob("applications.parquet"))
# Kaggle's input folder is read-only, so run the code from where it is instead of installing it
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "interpret-core"], check=True)
env = {**os.environ, "PYTHONPATH": str(code / "src")}
subprocess.run([sys.executable, "-m", "credit_risk.train", "--data", str(data),
                "--out", "/kaggle/working/credit_ebm.joblib", "--no-mlflow"], check=True, env=env)

import interpret, sklearn, pandas, lightgbm
print("Install these versions on your laptop:")
print(f"pip install interpret-core=={interpret.__version__} scikit-learn=={sklearn.__version__} "
      f"pandas=={pandas.__version__} lightgbm=={lightgbm.__version__}")
```

4. When it has finished, download `credit_ebm.joblib` from the **Output** tab into `models/`.
5. On your laptop, run the `pip install ...==...` line the notebook printed. A saved model only loads
   reliably with the same library versions.
6. Log it to MLflow without retraining:

```bash
python -m credit_risk.train --from-model models/credit_ebm.joblib --register
```
