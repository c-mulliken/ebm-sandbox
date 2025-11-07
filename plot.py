import torch
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import numpy as np
import os

def plot_energy_landscape(model, data_loader, num_samples=512, grid_size=50, save_path=None, show=False):
    """
    Plots E_theta(x) over a 2D PCA projection of MNIST samples.
    
    Parameters
    ----------
    model       : nn.Module
        Your trained EBM model
    data_loader : DataLoader
        PyTorch DataLoader for MNIST
    num_samples : int
        Number of MNIST samples to use for PCA
    grid_size   : int
        Resolution of the contour grid
    save_path   : str or None
        If provided, path to save the figure as a PNG
    show        : bool
        If True, displays the figure
    """
    device = next(model.parameters()).device

    # Gather num_samples from the data loader
    samples_list = []
    collected = 0
    for batch, _ in data_loader:
        batch = batch.to(device)
        samples_list.append(batch)
        collected += batch.size(0)
        if collected >= num_samples:
            break
    batch = torch.cat(samples_list, dim=0)[:num_samples]
    batch_flat = batch.view(num_samples, -1).cpu().numpy()

    # PCA
    pca = PCA(n_components=2)
    pca_coords = pca.fit_transform(batch_flat)

    # 2D grid
    x_min, x_max = pca_coords[:,0].min() - 1, pca_coords[:,0].max() + 1
    y_min, y_max = pca_coords[:,1].min() - 1, pca_coords[:,1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, grid_size),
                         np.linspace(y_min, y_max, grid_size))
    grid_points = np.stack([xx.ravel(), yy.ravel()], axis=1)

    # Map grid back to image space
    grid_flat = pca.inverse_transform(grid_points)
    grid_images = torch.tensor(grid_flat, dtype=torch.float32, device=device).view(-1, 1, 28, 28)

    # Compute energies
    with torch.no_grad():
        energies = model(grid_images).cpu().numpy().reshape(xx.shape)

    # Plot
    plt.figure(figsize=(8,6))
    contour = plt.contourf(xx, yy, energies, levels=50, cmap='viridis')
    plt.colorbar(contour, label='Energy Eθ(x)')
    plt.scatter(pca_coords[:,0], pca_coords[:,1], c='red', s=10, alpha=0.6, label='MNIST samples')
    plt.xlabel('PCA 1')
    plt.ylabel('PCA 2')
    plt.title(f'Energy landscape over 2D PCA ({num_samples} samples)')
    plt.legend()

    # Save figure
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')
        print(f"Saved energy landscape to {save_path}")

    # Show if requested
    if show:
        plt.show()
    else:
        plt.close()
