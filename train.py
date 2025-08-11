import os
import csv
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from transformers import GPT2Tokenizer

# --- Устройство ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Используем устройство: {device}")

# --- Модель ---
class ChatBot(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim):
        super(ChatBot, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=tokenizer.pad_token_id)
        self.rnn = nn.GRU(embedding_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        embedded = self.embedding(x)           # [B, T] -> [B, T, E]
        output, _ = self.rnn(embedded)         # [B, T, E] -> [B, T, H]
        logits = self.fc(output)                # [B, T, H] -> [B, T, V]
        return logits

# --- Датасет ---
class ChatDataset(Dataset):
    def __init__(self, file_path, tokenizer, max_len=128):
        self.data = []
        self.tokenizer = tokenizer
        self.max_len = max_len

        with open(file_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                input_text = row['input'].strip()
                output_text = row['output'].strip()

                input_ids = tokenizer.encode(
                    input_text,
                    add_special_tokens=True,
                    truncation=True,
                    max_length=self.max_len
                )
                output_ids = tokenizer.encode(
                    output_text,
                    add_special_tokens=True,
                    truncation=True,
                    max_length=self.max_len
                )
                self.data.append((input_ids, output_ids))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

# --- Collate-функция ---
def collate_fn(batch):
    input_ids_list, output_ids_list = zip(*batch)

    input_tensors = [torch.tensor(ids, dtype=torch.long) for ids in input_ids_list]
    output_tensors = [torch.tensor(ids, dtype=torch.long) for ids in output_ids_list]

    input_padded = pad_sequence(input_tensors, batch_first=True, padding_value=tokenizer.pad_token_id)

    # Для output сделаем сдвиг влево и pad -100 (игнорируем для loss)
    shifted_output = []
    for seq in output_tensors:
        if len(seq) > 1:
            shifted = seq[1:]
            shifted = torch.cat([shifted, torch.tensor([tokenizer.pad_token_id], dtype=torch.long)])
        else:
            shifted = torch.tensor([tokenizer.pad_token_id], dtype=torch.long)
        shifted_output.append(shifted)

    output_padded = pad_sequence(shifted_output, batch_first=True, padding_value=tokenizer.pad_token_id)

    # Выравниваем длину output под длину input
    max_len = input_padded.size(1)
    if output_padded.size(1) < max_len:
        pad_tensor = torch.full((output_padded.size(0), max_len - output_padded.size(1)), tokenizer.pad_token_id, dtype=torch.long)
        output_padded = torch.cat([output_padded, pad_tensor], dim=1)
    elif output_padded.size(1) > max_len:
        output_padded = output_padded[:, :max_len]

    # Для loss задаём ignore_index = pad_token_id
    # В training loop будет criterion = CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)

    return input_padded.to(device), output_padded.to(device)

if __name__ == "__main__":
    data_path = r"C:\Users\чмо\Desktop\ChatBotModel\train_data.csv"
    if not os.path.isfile(data_path):
        raise FileNotFoundError(f"Файл не найден: {data_path}")

    # Токенизатор ruGPT3small
    tokenizer = GPT2Tokenizer.from_pretrained("sberbank-ai/rugpt3small_based_on_gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    dataset = ChatDataset(data_path, tokenizer, max_len=128)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)

    model = ChatBot(
        vocab_size=tokenizer.vocab_size,
        embedding_dim=256,       # увеличим размер эмбеддинга для лучшего качества
        hidden_dim=512           # увеличим размер скрытого слоя
    ).to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
    optimizer = optim.Adam(model.parameters(), lr=5e-4)  # понизим lr для стабильности

    epochs = 20
    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for input_batch, output_batch in dataloader:
            optimizer.zero_grad()
            logits = model(input_batch)  # [B, T, V]

            B, T, V = logits.shape
            loss = criterion(logits.reshape(B * T, V), output_batch.reshape(B * T))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # градиентный клиппинг
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}")

    torch.save(model.state_dict(), "chatbot_model.pt")
    print("✅ Модель сохранена в chatbot_model.pt")
