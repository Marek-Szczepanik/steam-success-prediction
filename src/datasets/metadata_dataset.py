"""Dataset pro PyTorch: metadata a cílová proměnná, bez obrázků."""
import pandas as pd
import torch
from torch.utils.data import Dataset


class MetadataDataset(Dataset):
    """Hry jen s metadaty pro referenční MLP.

    Jeden vzorek je jedna hra: vektor metadat a cílová proměnná y.
    Všechna data jsou celou dobu v paměti.
    """

    def __init__(self, X: pd.DataFrame, y: pd.Series):
        """
        Args:
            X: Vstupy metadat z make_features().
            y: Cílová proměnná se stejným indexem.
        """
        self.meta = torch.tensor(X.to_numpy(), dtype=torch.float32)
        self.y = torch.tensor(y.to_numpy(), dtype=torch.float32)

    def __len__(self) -> int:
        """Počet vzorků."""
        return len(self.y)

    def __getitem__(self, i: int):
        """Vrátí i-tý vzorek: metadata [n_inputs] a y."""
        return self.meta[i], self.y[i]
