import json
from pathlib import Path

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


digits = load_digits()

# normalizar os pixels para valores entre 0 e 1
X = digits.data / 16.0
y = digits.target

# separar treinamento e teste
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# organizar os dados p navegador
dataset = {
    "X_train": X_train.tolist(),
    "y_train": y_train.tolist(),
    "X_test": X_test.tolist(),
    "y_test": y_test.tolist()
}

# salvar JSON
output = Path("data/digits.json")
output.parent.mkdir(exist_ok=True)

with output.open("w", encoding="utf-8") as file:
    json.dump(dataset, file)

print("Base preparada com sucesso!")
print(f"Imagens para treinamento: {len(X_train)}")
print(f"Imagens para teste: {len(X_test)}")
print(f"Quantidade de entradas por imagem: {X_train.shape[1]}")
print(f"Arquivo salvo em: {output}")
