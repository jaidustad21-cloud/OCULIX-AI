import sys
sys.path.append(".")

from dataset.dataset_loader import FundusDataset


csv_path = r"D:\Master Datasets\master datasets\data\master\train.csv"

image_folder = r"D:\Master Datasets\master datasets\data\master\images"


dataset = FundusDataset(
    csv_file=csv_path,
    image_dir=image_folder
)


print("Total images:", len(dataset))


image, label = dataset[0]


print("Image shape:", image.size)
print("Label:", label)