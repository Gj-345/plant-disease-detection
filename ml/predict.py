import os
import torch
from torchvision import transforms
from PIL import Image
import joblib
from model import create_model

MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')
IMAGE_SIZE = 224

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load the model and class names
def load_model():
    class_names = joblib.load(f'{MODELS_DIR}/class_names.pkl')
    model = create_model(len(class_names))
    model.load_state_dict(torch.load(
        f'{MODELS_DIR}/best_model.pth',
        map_location=device
    ))
    model.eval()
    model.to(device)
    return model, class_names

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

def predict(image_path: str):
    model, class_names = load_model()

    # Load and preprocess the image
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

    # Top 3 predictions
    top3_prob, top3_idx = probabilities.topk(3)

    results = []
    for prob, idx in zip(top3_prob, top3_idx):
        results.append({
            'class': class_names[idx.item()].replace('_', ' '),
            'confidence': round(prob.item() * 100, 2)
        })

    return results

if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        results = predict(sys.argv[1])
        for r in results:
            print(f"{r['class']}: {r['confidence']}%")