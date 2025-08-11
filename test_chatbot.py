import torch
import torch.nn as nn
from transformers import GPT2Tokenizer

# --- Определение модели (копия из обучающего скрипта) ---
class ChatBot(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim):
        super(ChatBot, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.rnn = nn.GRU(embedding_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        embedded = self.embedding(x)       # [B, T] -> [B, T, E]
        output, _ = self.rnn(embedded)     # [B, T, E] -> [B, T, H]
        logits = self.fc(output)           # [B, T, H] -> [B, T, V]
        return logits

# --- Загрузка токенизатора и модели ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = GPT2Tokenizer.from_pretrained("sberbank-ai/rugpt3small_based_on_gpt2")
tokenizer.pad_token = tokenizer.eos_token

model = ChatBot(vocab_size=tokenizer.vocab_size, embedding_dim=128, hidden_dim=256).to(device)
model.load_state_dict(torch.load("chatbot_model.pt", map_location=device))
model.eval()

# --- Генерация ответа ---
def generate_reply(input_text, max_len=50):
    input_ids = tokenizer.encode(input_text, add_special_tokens=True, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(input_ids)
        predictions = torch.argmax(outputs, dim=-1)
        predicted_ids = predictions[0].tolist()

    input_len = input_ids.size(1)
    response_ids = predicted_ids[input_len:]
    if not response_ids:
        response_ids = predicted_ids
    response_text = tokenizer.decode(response_ids, skip_special_tokens=True)
    return response_text

# --- Цикл общения ---
while True:
    user_input = input("Ты: ")
    if user_input.lower() in ["выход", "exit", "quit"]:
        break
    reply = generate_reply(user_input)
    print("Бот:", reply)
