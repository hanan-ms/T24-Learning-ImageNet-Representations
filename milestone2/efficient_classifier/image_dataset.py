import torch
from torch.utils.data import Dataset

class ImageDataset(Dataset):
    def __init__(self, images, labels, indices):
        self.images = images
        self.labels = labels
        self.indices = indices
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, position):
        image_index = int(self.indices[position])
        image = torch.tensor(self.images[image_index], dtype=torch.float32)
        image = image.permute(2, 0, 1) / 255.0
        label = torch.tensor(int(self.labels[image_index]), dtype=torch.long)
        return image, label
