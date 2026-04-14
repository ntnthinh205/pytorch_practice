import torch
from pathlib import Path

from tqdm.auto import tqdm

def save_model(model: torch.nn.Module,
               target_dir: str,
               model_name: str):
  # Create target directory
  target_dir_path = Path(target_dir)
  target_dir_path.mkdir(parents=True,
                        exist_ok=True)

  # Create model save path
  assert model_name.endswith(".pth") or model_name.endswith(".pt"), "model_name should end with '.pt' or '.pth'"
  model_save_path = target_dir_path / model_name

  # Save the model state_dict()
  print(f"[INFO] Saving model to: {model_save_path}")
  torch.save(obj=model.state_dict(),
             f=model_save_path)

             
def plot_loss_curves(results: dict):
  import matplotlib.pyplot as plt

  train_loss = results["train_loss"]
  test_loss = results["test_loss"]

  train_acc = results["train_acc"]
  test_acc = results["test_acc"]

  epochs = range(len(train_loss))

  # Plot loss curves
  plt.figure(figsize=(15, 7))
  plt.subplot(1, 2, 1)
  plt.plot(epochs, train_loss, label="train_loss")
  plt.plot(epochs, test_loss, label="test_loss")
  plt.title("Loss Curves")
  plt.xlabel("Epochs")
  plt.legend()

  # Plot accuracy curves
  plt.subplot(1, 2, 2)
  plt.plot(epochs, train_acc, label="train_acc")
  plt.plot(epochs, test_acc, label="test_acc")
  plt.title("Accuracy Curves")
  plt.xlabel("Epochs")
  plt.legend()

  
def confusion_matrix(preds, labels):
  """
  Returns a confusion matrix as a tensor of shape (num_classes, num_classes)
  where rows correspond to the true labels and columns correspond to the predicted labels.
  """
  num_classes = len(torch.unique(labels))
  conf_matrix = torch.zeros(num_classes, num_classes, dtype=torch.int64)

  for t, p in zip(labels.view(-1), preds.view(-1)):
    conf_matrix[t.long(), p.long()] += 1

  return conf_matrix