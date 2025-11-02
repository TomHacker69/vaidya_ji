import os, torch, torch.nn as nn, torch.optim as optim, shutil, glob
from torchvision import transforms, models
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

os.makedirs('models', exist_ok=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

src='data/images_demo'
dst0='data/images_demo_class/0'; dst1='data/images_demo_class/1'
if os.path.exists('data/images_demo_class'): shutil.rmtree('data/images_demo_class')
os.makedirs(dst0, exist_ok=True); os.makedirs(dst1, exist_ok=True)
for f in glob.glob(os.path.join(src,'0_*.png')): shutil.copy(f,dst0)
for f in glob.glob(os.path.join(src,'1_*.png')): shutil.copy(f,dst1)

transform = transforms.Compose([transforms.Resize((128,128)),transforms.ToTensor()])
dataset = ImageFolder('data/images_demo_class', transform=transform)
train_len=int(0.8*len(dataset)); val_len=len(dataset)-train_len
train_ds,val_ds=random_split(dataset,[train_len,val_len])
train_loader=DataLoader(train_ds,batch_size=16,shuffle=True)
val_loader=DataLoader(val_ds,batch_size=16,shuffle=False)

model=models.resnet18(pretrained=True)
model.fc=nn.Linear(model.fc.in_features,2)
model=model.to(device)
criterion=nn.CrossEntropyLoss(); optimizer=optim.Adam(model.parameters(),lr=1e-4)
for epoch in range(3):
    model.train(); running=0
    for imgs,labels in tqdm(train_loader,desc=f'Epoch {epoch+1}'):
        imgs,labels=imgs.to(device),labels.to(device)
        optimizer.zero_grad(); out=model(imgs); loss=criterion(out,labels); loss.backward(); optimizer.step()
        running+=loss.item()
    print('Train loss',running/len(train_loader))
model.eval()
torch.save(model.state_dict(),'models/resnet_demo.pth')
print('Saved image model to models/resnet_demo.pth')