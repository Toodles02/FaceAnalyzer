import torch 
from PIL import Image
from torchvision import transforms
from facenet_pytorch import InceptionResnetV1


model = InceptionResnetV1(pretrained="vggface2")

# returns (embeddings, name)
def create_embedding(images, name): 
    transform = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    img_tensors = [] 
    for img in images:

        i = Image.fromarray(img)
        
        tensor = transform(i)
        img_tensors.append(tensor)

    batch_tensor = torch.stack(img_tensors)

    model.eval() 
    with torch.no_grad():
        embeddings = model(batch_tensor)

    return embeddings, name




