import glob
import os
from typing import Dict
from typing import List
from typing import Optional

import mlflow
import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader
from transformers import RobertaForSequenceClassification

from fake_news.model.base import Model
from fake_news.model.base import compute_binary_metrics
from fake_news.utils.dataloaders import FakeNewsTorchDataset
from fake_news.utils.features import Datapoint


class RobertaModule(pl.LightningModule):
    def __init__(self, config: Dict):
        super().__init__()
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        full_model_output_path = os.path.join(base_dir, config["model_output_path"])
        self.config = config
        self.save_hyperparameters(config)
        self._val_losses: List[torch.Tensor] = []
        self.classifier = RobertaForSequenceClassification.from_pretrained(config["type"],
                                                                           cache_dir=full_model_output_path)
    
    def forward(self,
                input_ids: np.array,
                attention_mask: np.array,
                token_type_ids: np.array,
                labels: np.array):
        output = self.classifier(input_ids=input_ids,
                                 attention_mask=attention_mask,
                                 token_type_ids=token_type_ids,
                                 labels=labels
                                 )
        return output
    
    def training_step(self, batch, batch_idx):
        output = self(input_ids=batch["ids"],
                      attention_mask=batch["attention_mask"],
                      token_type_ids=batch["type_ids"],
                      labels=batch["label"])
        self.log("train_loss", output[0])
        print(f"Train Loss: {output[0]}")
        return output[0]
    
    def validation_step(self, batch, batch_idx):
        output = self(input_ids=batch["ids"],
                      attention_mask=batch["attention_mask"],
                      token_type_ids=batch["type_ids"],
                      labels=batch["label"])
        self.log("val_loss", output[0])
        self._val_losses.append(output[0].detach())
        return output[0]
    
    def on_validation_epoch_end(self) -> None:
        # Lightning 2.x removed `validation_epoch_end`; aggregate manually instead.
        if not self._val_losses:
            return
        avg_val_loss = float(torch.stack(self._val_losses).mean())
        self._val_losses.clear()
        if mlflow.active_run() is not None:
            mlflow.log_metric("avg_val_loss", avg_val_loss, self.current_epoch)
        print(f"Avg val loss: {avg_val_loss}")
    
    def test_step(self, batch, batch_idx):
        output = self(input_ids=batch["ids"],
                      attention_mask=batch["attention_mask"],
                      token_type_ids=batch["type_ids"],
                      labels=batch["label"])
        self.log("test_loss", output[0])
        return output[0]
    
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.config["learning_rate"])
        return optimizer


def _find_best_checkpoint(model_output_path: str) -> str:
    """Return the checkpoint with the lowest validation loss in ``model_output_path``."""
    candidates = glob.glob(os.path.join(model_output_path, "*.ckpt"))
    if not candidates:
        raise FileNotFoundError(f"No .ckpt files found in {model_output_path}")
    
    def _val_loss(path: str) -> float:
        name = os.path.basename(path)
        try:
            return float(name.rsplit("val_loss=", 1)[1].replace(".ckpt", ""))
        except (IndexError, ValueError):
            return float("inf")
    
    return min(candidates, key=_val_loss)


class RobertaModel(Model):
    def __init__(self, config: Dict, load_from_ckpt: bool = False):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if load_from_ckpt:
            # Use an explicit `checkpoint_path` from the config if present, otherwise
            # pick the best checkpoint saved by ModelCheckpoint (lowest val loss).
            ckpt_path = config.get("checkpoint_path") or _find_best_checkpoint(config["model_output_path"])
            self.model = RobertaModule.load_from_checkpoint(ckpt_path, config=config)
        else:
            self.model = RobertaModule(config)
            checkpoint_callback = ModelCheckpoint(monitor="val_loss",
                                                  mode="min",
                                                  dirpath=config["model_output_path"],
                                                  filename="roberta-model-epoch={epoch}-val_loss={val_loss:.4f}",
                                                  auto_insert_metric_name=False,
                                                  save_weights_only=True)
            
            self.trainer = Trainer(max_epochs=self.config["num_epochs"],
                                   accelerator="auto",
                                   devices=1,
                                   callbacks=[checkpoint_callback],
                                   logger=False)
    
    def train(self,
              train_datapoints: List[Datapoint],
              val_datapoints: List[Datapoint],
              cache_featurizer: bool = False) -> None:
        train_data = FakeNewsTorchDataset(self.config, train_datapoints)
        val_data = FakeNewsTorchDataset(self.config, val_datapoints)
        pin_memory = torch.cuda.is_available()
        train_dataloader = DataLoader(train_data,
                                      shuffle=True,
                                      batch_size=self.config["batch_size"],
                                      pin_memory=pin_memory)
        val_dataloader = DataLoader(val_data,
                                    shuffle=False,
                                    batch_size=16,
                                    pin_memory=pin_memory)
        
        self.trainer.fit(self.model,
                         train_dataloaders=train_dataloader,
                         val_dataloaders=val_dataloader)
    
    def compute_metrics(self, eval_datapoints: List[Datapoint], split: Optional[str] = None) -> Dict:
        expected_labels = [datapoint.label for datapoint in eval_datapoints]
        predicted_proba = self.predict(eval_datapoints)
        predicted_labels = np.argmax(predicted_proba, axis=1)
        return compute_binary_metrics(expected_labels, predicted_labels, predicted_proba, split)
    
    def predict(self, datapoints: List[Datapoint]) -> np.array:
        data = FakeNewsTorchDataset(self.config, datapoints)
        dataloader = DataLoader(data,
                                batch_size=self.config["batch_size"],
                                pin_memory=torch.cuda.is_available())
        self.model.eval()
        predicted = []
        # Previously hard-coded `.cuda()`, which crashed on CPU-only machines.
        self.model.to(self.device)
        with torch.no_grad():
            for batch in dataloader:
                output = self.model(input_ids=batch["ids"].to(self.device),
                                    attention_mask=batch["attention_mask"].to(self.device),
                                    token_type_ids=batch["type_ids"].to(self.device),
                                    labels=batch["label"].to(self.device))
                # Return probabilities (like the random forest) instead of raw logits
                predicted.append(torch.softmax(output[1], dim=-1))
        return torch.cat(predicted, dim=0).cpu().numpy()
    
    def get_params(self) -> Dict:
        return {}
