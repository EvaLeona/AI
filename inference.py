import os
import torch
import torch.nn as nn
from transformers import GPT2Tokenizer

# --- Определение модели (параметры должны совпадать с тренировочной) ---
class ChatBot(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim):
        super(ChatBot, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.rnn = nn.GRU(embedding_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        embedded = self.embedding(x)
        output, _ = self.rnn(embedded)
        logits = self.fc(output)
        return logits

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Пути
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "chatbot_model.pt")

    # Токенизатор
    tokenizer = GPT2Tokenizer.from_pretrained("sberbank-ai/rugpt3small_based_on_gpt2")
    tokenizer.pad_token = tokenizer.eos_token  # GPT2 не имеет pad_token по умолчанию

    # Модель — параметры должны совпадать с сохранёнными!
    model = ChatBot(
        vocab_size=tokenizer.vocab_size,
        embedding_dim=256,    # ВАЖНО: 256, а не 128
        hidden_dim=512        # ВАЖНО: 512, а не 256
    ).to(device)

    # Загружаем веса
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Ввод пользователя
    input_text = input("Введите фразу: ")
    input_ids = tokenizer.encode(input_text, add_special_tokens=True)
    input_tensor = torch.tensor([input_ids], dtype=torch.long).to(device)

    # Прогон через модель
    with torch.no_grad():
        outputs = model(input_tensor)

    # Берём argmax по словарю для каждого токена на выходе
    predicted_ids = torch.argmax(outputs, dim=2).squeeze().tolist()

    # Декодируем в текст, игнорируем спецтокены
    response = tokenizer.decode(predicted_ids, skip_special_tokens=True)
    print("Бот ответил:", response)
