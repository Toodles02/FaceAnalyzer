import torch 
from PIL import Image
from torchvision import transforms
from facenet_pytorch import InceptionResnetV1

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = InceptionResnetV1(pretrained="vggface2").to(device)
model.eval() # Eval mode to ensure dropout layers or etc are not used
transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

# returns (embeddings, name)
def create_embedding(images, name, batch_size=64): 

    all_embeddings = []
    # Implement batch processing, starting at index 0
    # to the size of all images, and incrementing by batch_size
    for i in range(0, len(images), batch_size):
        batch_imgs = images[i:i+batch_size] # index the next 64 images(next batch)
        batch_tensor = torch.stack([transform(Image.fromarray(img)) for img in batch_imgs]).to(device)
        with torch.no_grad():
            embeddings = model(batch_tensor)
        all_embeddings.append(embeddings.cpu())

    all_embeddings = torch.cat(all_embeddings) # convert to torch tensor format

    return all_embeddings, name




