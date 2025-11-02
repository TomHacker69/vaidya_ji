import numpy as np
import pandas as pd
import os
from torchvision import transforms
from torchvision.datasets import CIFAR10
from torchvision.utils import save_image

os.makedirs('data', exist_ok=True)
os.makedirs('data/images_demo', exist_ok=True)

np.random.seed(42)
n = 800
age = np.random.randint(21, 80, size=n)
bmi = np.round(np.random.normal(28, 6, size=n), 1)
glucose = np.round(np.random.normal(120, 30, size=n))
bp = np.round(np.random.normal(70, 10, size=n))
risk_score = 0.02*(age-20) + 0.03*(bmi-20) + 0.01*(glucose-70) + np.random.normal(0,1,size=n)
outcome = (risk_score > np.percentile(risk_score, 62)).astype(int)
df = pd.DataFrame({'Age': age,'BMI': bmi,'Glucose': glucose,'BP': bp,'Outcome': outcome})
df.to_csv('data/pima_synthetic.csv', index=False)
print('Saved data/pima_synthetic.csv')

transform = transforms.Compose([transforms.ToTensor()])
cifar = CIFAR10(root='data', train=True, download=True, transform=transform)
saved0 = saved1 = 0
for i in range(len(cifar)):
    img, label = cifar[i]
    if label == 0 and saved0 < 100:
        save_image(img, f'data/images_demo/0_{saved0}.png')
        saved0 += 1
    if label == 1 and saved1 < 100:
        save_image(img, f'data/images_demo/1_{saved1}.png')
        saved1 += 1
    if saved0 >= 100 and saved1 >= 100:
        break
print('Saved demo images.')