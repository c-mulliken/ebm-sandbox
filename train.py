import torch
from torch.utils.data import DataLoader
import torchvision
from torchvision.datasets import MNIST
from torchvision import transforms

from models import EBM
from plot import plot_energy_landscape

if __name__ == "__main__":
    # hyperparameters
    batch_size = 64
    learning_rate = 1e-4
    langevin_step_size = 0.01
    langevin_noise = 0.005
    langevin_steps = 50
    buffer_size = 2000
    prob_sample_buffer = 0.95
    regularization_alpha = 1e-3
    num_epochs = 20

    # data loader
    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = MNIST(root='./data', train=True, transform=transform, download=True)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # model, optimizer
    model = EBM().cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    replay_buffer = torch.randn(buffer_size, 1, 28, 28).cpu()

    for epoch in range(num_epochs):
        for i, (data, _) in enumerate(train_loader):
            data = data.cuda()

            # Sample from replay buffer
            if torch.rand(1).item() < prob_sample_buffer:
                idx = torch.randint(0, buffer_size, (batch_size,))
                samples = replay_buffer[idx].cuda()
            else:
                samples = torch.randn(batch_size, 1, 28, 28).cuda()

            samples.requires_grad = True
            for _ in range(langevin_steps):
                energy = model(samples)
                grad = torch.autograd.grad(energy.sum(), samples)[0]
                samples.data -= 0.5 * langevin_step_size * grad
                samples.data += langevin_noise * torch.randn_like(samples).cuda()
                samples = samples.clamp(0, 1).detach()
                samples.requires_grad = True

            # compute gradient
            pos_energy = model(data)
            neg_energy = model(samples)
            loss = (pos_energy.mean() - neg_energy.mean()) \
                 + regularization_alpha * ((pos_energy ** 2).mean() + (neg_energy ** 2).mean())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # update replay buffer
            with torch.no_grad():
                replay_buffer[idx] = samples.cpu()
            
            if i % 50 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}")
        
        # print epoch completion, save sample images or model checkpoints as needed
        print(f"Epoch [{epoch+1}/{num_epochs}] completed.")
        print("Saving sample images...")
        with torch.no_grad():
            sample_images = samples[:16].cpu()
            grid = torchvision.utils.make_grid(sample_images, nrow=4)
            torchvision.utils.save_image(grid, f'plots/samples_epoch_{epoch+1}.png')
        # plot energy landscape
        plot_energy_landscape(model, train_loader, save_path=f'plots/energy_landscape_epoch_{epoch+1}.png', show=False)

    print("Training completed.")
    print("Saving final model...")
    torch.save(model.state_dict(), 'ebm_mnist.pth')
