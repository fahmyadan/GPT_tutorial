import torch 
from torch.utils.data import DataLoader, Dataset
import numpy as np 
import pytorch_lightning as pl 
import datasets
import os 
from pathlib import Path
import pickle

class ShakespeareDataset(Dataset):
    def __init__(self, data, seq_len):
        self.data = data
        self.seq_len = seq_len

    def __len__(self):
        return len(self.data) - self.seq_len - 1

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.seq_len]
        y = self.data[idx + 1 : idx + self.seq_len + 1]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)

class ShakespeareData(pl.LightningDataModule):
    
    def __init__(self, batch_size, seq_len, save_path= None) -> None:
        super().__init__()

        self.batch_size = batch_size
        self.seq_len = seq_len 
        if save_path:
            self.savepath = save_path
        else: 
            self.savepath = Path(__file__).parents[0]
    def prepare_data(self) -> None:

        datasets.load_dataset("karpathy/tiny_shakespeare", trust_remote_code=True)
        return 

        
    def setup(self, stage: str=None) -> None:
        
        dataset = datasets.load_dataset("karpathy/tiny_shakespeare")
        text = []
        # text = "\n".join(dataset["text"])
        text.extend(dataset["train"]["text"])
        text.extend(dataset['validation']["text"])
        text.extend(dataset['test']["text"])
        text = "\n".join(text)
        self.vocabulary = sorted(set(text))
        self.vocab_size = len(self.vocabulary)
        self.stoi = {ch: i for i, ch in enumerate(self.vocabulary)}
        self.itos = {i: ch for ch, i in self.stoi.items()}
        
        encoded = torch.tensor([self.stoi[c] for c in text], dtype=torch.long)

        split = int(0.9 * len(encoded))
        self.train_data = encoded[:split]
        self.val_data = encoded[split:]


        self.train_dataset = ShakespeareDataset(self.train_data, self.seq_len)
        self.val_dataset = ShakespeareDataset(self.val_data, self.seq_len)

        filename = os.path.join(self.savepath,"metadata.pkl")

        if not os.path.exists(filename):
            metadata = {"stoi": self.stoi, "itos": self.itos}
            with open(filename, "wb") as f: 
                pickle.dump(metadata, f) 


    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
        )

    def val_dataloader(self):
        
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,

        )
