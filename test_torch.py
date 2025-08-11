import torch

print("CUDA доступна:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Имя GPU:", torch.cuda.get_device_name(0))
else:
    print("⚠️ CUDA недоступна. Проверь драйверы или версию torch.")
