
import torchvision
import os

dataset = torchvision.datasets.CIFAR10(
    root="./data",
    train=True,
    download=True
)

classes = dataset.classes

base_dir = "./mini_cifar_100"
os.makedirs(base_dir, exist_ok=True)

for cls in classes:
    os.makedirs(os.path.join(base_dir, cls), exist_ok=True)

count_per_class = {cls: 0 for cls in classes}
max_per_class = 10

for img, label in dataset:
    class_name = classes[label]

    if count_per_class[class_name] < max_per_class:
        img.save(f"{base_dir}/{class_name}/{count_per_class[class_name]}.png")
        count_per_class[class_name] += 1

    if all(count == max_per_class for count in count_per_class.values()):
        break

print("✅ Done!")