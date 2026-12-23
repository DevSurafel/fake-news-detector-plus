from abc import ABC
from abc import abstractmethod
from typing import Dict
from typing import List
from typing import Optional

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import f1_score
from sklearn.metrics import roc_auc_score

from fake_news.utils.features import Datapoint


class Model(ABC):
    @abstractmethod
    def train(self,
              train_datapoints: List[Datapoint],
              val_datapoints: List[Datapoint],
              cache_featurizer: Optional[bool] = False) -> None:
        """
        Performs training of model. The exact train implementations are model specific.
        :param train_datapoints: List of train datapoints
        :param val_datapoints: List of validation datapoints that can be used
        :param cache_featurizer: Whether or not to cache the model featurizer
        :return:
        """
        pass
    
    @abstractmethod
    def predict(self, datapoints: List[Datapoint]) -> np.array:
        """
        Performs inference of model on collection of datapoints. Returns an
        array of model predictions. This should only be called after the model
        has been trained.
        :param datapoints: List of datapoints to perform inference on
        :return: Array of predictions
        """
        pass
    
    @abstractmethod
    def compute_metrics(self, eval_datapoints: List[Datapoint], split: Optional[str] = None) -> Dict:
        """
        Compute a set of model-specifc metrics on the provided set of datapoints.
        :param eval_datapoints: Datapoints to compute metrics for
        :param split: Data split on which metrics are being computed
        :return: A dictionary mapping from the name of the metric to its value
        """
        pass
    
    @abstractmethod
    def get_params(self) -> Dict:
        """
        Return the model-specific parameters such as number of hidden-units in the case
        of a neural network or number of trees for a random forest
        :return: Dictionary containing the model parameters
        """
        pass


def compute_binary_metrics(expected_labels: List[bool],
                           predicted_labels: np.ndarray,
                           predicted_proba: np.ndarray,
                           split: Optional[str] = None) -> Dict[str, float]:
    """
    Shared evaluation for the binary (fake vs. real) task, used by every model.
    Keys are prefixed with the split name, e.g. ``"val f1"``. AUC is reported as
    NaN when only one class is present, instead of raising.
    """
    expected = [int(label) for label in expected_labels]
    predicted = [int(label) for label in predicted_labels]
    accuracy = accuracy_score(expected, predicted)
    f1 = f1_score(expected, predicted, zero_division=0)
    try:
        auc = roc_auc_score(expected, predicted_proba[:, 1])
    except ValueError:
        auc = float("nan")
    tn, fp, fn, tp = confusion_matrix(expected, predicted, labels=[0, 1]).ravel()
    split_prefix = "" if split is None else split
    return {
        f"{split_prefix} f1": float(f1),
        f"{split_prefix} accuracy": float(accuracy),
        f"{split_prefix} auc": float(auc),
        f"{split_prefix} true negative": int(tn),
        f"{split_prefix} false negative": int(fn),
        f"{split_prefix} false positive": int(fp),
        f"{split_prefix} true positive": int(tp),
    }
