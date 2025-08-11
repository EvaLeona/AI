import torch
from transformers import GPT2Tokenizer

# Определение класса модели (если нет model.py)
class GRUChatbot(torch.nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim):
        super(GRUChatbot, self).__init__()
        self.embedding = torch.nn.Embedding(vocab_size, embedding_dim)
        self.gru = torch.nn.GRU(embedding_dim, hidden_dim, batch_first=True)
        self.fc = torch.nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        output, _ = self.gru(x)
        return self.fc(output)

# Настройка устройства
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Используем устройство: {device}")

# Загрузка токенизатора
tokenizer = GPT2Tokenizer.from_pretrained("sberbank-ai/rugpt3small")
tokenizer.pad_token = tokenizer.eos_token

# Параметры модели (должны совпадать с обучением)
embedding_dim = 256
hidden_dim = 512
max_len = 50

# Создание и загрузка модели
model = GRUChatbot(vocab_size=tokenizer.vocab_size, embedding_dim=embedding_dim, hidden_dim=hidden_dim).to(device)
model.load_state_dict(torch.load(r"C:\Users\чмо\Desktop\ChatBotModel\chatbot_model.pt", map_location=device))
model.eval()

# Функция генерации ответа
def generate_response(input_text, max_gen_len=max_len):
    input_ids = tokenizer.encode(input_text, return_tensors="pt", truncation=True, max_length=64).to(device)
    generated_ids = input_ids.clone()

    for _ in range(max_gen_len):
        with torch.no_grad():
            outputs = model(generated_ids)  # [1, seq_len, vocab_size]
        next_token_logits = outputs[0, -1, :]
        probs = torch.softmax(next_token_logits / 0.9, dim=0)
        predicted_id = torch.multinomial(probs, num_samples=1).item()

        if predicted_id == tokenizer.eos_token_id:
            break

        predicted_tensor = torch.tensor([[predicted_id]], dtype=torch.long).to(device)
        generated_ids = torch.cat([generated_ids, predicted_tensor], dim=1)

    response_ids = generated_ids[0, input_ids.size(1):]
    response = tokenizer.decode(response_ids, skip_special_tokens=True)
    return response.strip()

# Основной цикл общения
if __name__ == "__main__":
    print("Чат-бот готов к общению! Введите 'выход' для завершения.")
    while True:
        user_input = input("Вы: ")
        if user_input.lower() in ["выход", "exit"]:
            break
        reply = generate_response(user_input)
        print("Бот:", reply if reply else "[Пустой ответ]")
