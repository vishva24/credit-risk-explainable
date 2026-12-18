"""MLflow wrapper, so the registered model scores and decides like the API does."""

import mlflow.pyfunc
import pandas as pd

from .model import CreditModel


class CreditPyfunc(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.model = CreditModel.load(context.artifacts["model"])

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        records = model_input.astype(object).where(model_input.notna(), None).to_dict("records")
        risk = self.model.predict(records)
        return pd.DataFrame({"risk": risk, "decision": self.model.decide(records)})
