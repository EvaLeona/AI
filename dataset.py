import csv
import torch
from torch.utils.data import Dataset

class ChatDataset(Dataset):
    def __init__(self, file_path, tokenizer, max_len=128):
        self.data = []
        self.tokenizer = tokenizer
        with open(file_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                input_text = row['input']
                output_text = row['output']
                input_ids = tokenizer.encode(input_text, add_special_tokens=True,
                                             truncation=True, max_length=max_len)
                output_ids = tokenizer.encode(output_text, add_special_tokens=True,
                                              truncation=True, max_length=max_len)
                self.data.append((input_ids, output_ids))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]
