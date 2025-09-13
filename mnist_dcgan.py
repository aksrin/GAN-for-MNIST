import os, math, torch, torchvision
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets,transforms, utils as vutils

image_size=28
channels=1
z_dim=100
generator_features=128
discriminator_features=128
batch_size=128
epochs=25
lr=2e-4
beta1=0.5
beta2=0.999
sample_every=1
out_dir="mnist_gan_out"
os.makedirs(out_dir,exist_ok=True)
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device: ",device)
transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize((0.5,),(0.5,))])
ds=datasets.MNIST(root="./data",train=True,download=True,transform=transform)
dl=DataLoader(ds,batch_size=batch_size,shuffle=True,pin_memory=False)
class Generator(nn.Module):
    def __init__(self,z_dim=100,generator_features=128,channels=1):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(z_dim,7*7*generator_features),nn.BatchNorm1d(7*7*generator_features),nn.ReLU(True))
        self.conv=nn.Sequential(nn.Upsample(scale_factor=2,mode="nearest"),nn.Conv2d(generator_features,generator_features//2,3,padding=1),nn.BatchNorm2d(generator_features//2),nn.ReLU(True),nn.Upsample(scale_factor=2,mode="nearest"),nn.Conv2d(generator_features//2,generator_features//4,3,padding=1),nn.BatchNorm2d(generator_features//4),nn.ReLU(True),nn.Conv2d(generator_features//4,channels,3,padding=1),nn.Tanh())
    def forward(self,z):
        x=self.net(z)
        x=x.view(x.size(0),-1,7,7)
        return self.conv(x)

class Discriminator(nn.Module):
    def __init__(self,channels=1,discriminator_features=128):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(channels,discriminator_features//4,4,stride=2,padding=1),nn.LeakyReLU(0.2,inplace=True),nn.Conv2d(discriminator_features//4,discriminator_features//2,4,stride=2,padding=1),nn.BatchNorm2d(discriminator_features//2),nn.LeakyReLU(0.2,inplace=True),nn.Conv2d(discriminator_features//2,discriminator_features,3,stride=1,padding=1),nn.BatchNorm2d(discriminator_features),nn.LeakyReLU(0.2,inplace=True),nn.Flatten(),nn.Linear(7*7*discriminator_features,1),nn.Sigmoid())
    def forward(self,x):
        return self.net(x).view(-1)

G=Generator(z_dim,generator_features,channels).to(device)
D=Discriminator(channels,discriminator_features).to(device)

def weights_init(m):
    if isinstance(m,(nn.Conv2d,nn.ConvTranspose2d,nn.Linear)):
        nn.init.normal_(m.weight,mean=0.0,std=0.02)
        if getattr(m,"bias",None) is not None:
            nn.init.zeros_(m.bias)
    if isinstance(m,(nn.BatchNorm2d,nn.BatchNorm1d)):
        nn.init.normal_(m.weight,1.0,0.02)
        nn.init.zeros_(m.bias)

G.apply(weights_init); D.apply(weights_init)
criterion=nn.BCELoss()
opt_G=torch.optim.Adam(G.parameters(),lr=lr,betas=(beta1,beta2))
opt_D=torch.optim.Adam(D.parameters(),lr=lr,betas=(beta1,beta2))
fixed_z=torch.randn(64,z_dim,device=device)
for epoch in range(1,epochs+1):
    G.train(); D.train()
    running_d, running_g=0.0,0.0
    for real, _ in dl:
        real=real.to(device)
        b=real.size(0)
        z=torch.randn(b,z_dim,device=device)
        fake=G(z).detach()
        y_real=torch.full((b,),0.9,device=device)
        y_fake=torch.zeros(b,device=device)
        D.zero_grad(set_to_none=True)
        pred_real=D(real)
        loss_real=criterion(pred_real,y_real)
        pred_fake=D(fake)
        loss_fake=criterion(pred_fake,y_fake)
        loss_D=loss_real+loss_fake
        loss_D.backward()
        opt_D.step()
        z=torch.randn(b,z_dim,device=device)
        G.zero_grad(set_to_none=True)
        gen=G(z)
        y_gen=torch.ones(b,device=device)
        pred=D(gen)
        loss_G=criterion(pred,y_gen)
        loss_G.backward()
        opt_G.step()
        running_d+=loss_D.item()*b
        running_g+=loss_G.item()*b
    epoch_d=running_d/len(ds)
    epoch_g=running_g/len(ds)
    print(f"Epoch {epoch:02d}/{epochs} | D: {epoch_d:.4f} | G: {epoch_g:.4f}")
    if epoch % sample_every==0:
        G.eval()
        with torch.no_grad():
            samples=G(fixed_z).cpu()*0.5+0.5
        grid_path=os.path.join(out_dir,f"samples_epoch_{epoch:03d}.png")
        vutils.save_image(samples,grid_path,nrow=8)
        print("Saved",grid_path)

torch.save(G.state_dict(),os.path.join(out_dir,"generator.pt"))
torch.save(D.state_dict(),os.path.join(out_dir,"discriminator.pt"))
print("Training complete. Samples/weights in: ",out_dir)
