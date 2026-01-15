import numpy as np

data = np.load("model_weights.npz")

# print("Contenu du fichier :")
for key in data.files:
    arr = data[key]
    print(f"{key}: shape = {arr.shape}")
# print(data[1].shape())
# print(data[2].shape())
# for key in data.files:
#     print(f"\n{key}:")
#     print(data[key])
