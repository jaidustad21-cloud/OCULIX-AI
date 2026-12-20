import torch
from PIL import Image
import sys
import os

# Add main project directory to Python path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from models.hybrid_model import HybridDRModel
from utils.transforms import val_transform
from gradcam import GradCAM, create_heatmap


device = "cuda" if torch.cuda.is_available() else "cpu"


# Load model
model = HybridDRModel(num_classes=5)


MODEL_PATH = os.path.join(
    BASE_DIR,
    "checkpoints",
    "best_model.pth"
)


model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)


model.to(device)
model.eval()


classes = [
    "No DR",
    "Mild DR",
    "Moderate DR",
    "Severe DR",
    "Proliferative DR"
]


medical_info = {

    "No DR": {
        "why": "No significant diabetic retinal damage patterns were detected. The retinal image appears within normal screening limits.",
        "risk": "Maintaining diabetes control is important because diabetic retinal changes can develop over time.",
        "action": "• Maintain healthy blood glucose levels\n• Regular exercise and balanced diet\n• Continue diabetes monitoring",
        "checkup": "Eye screening every 12 months"
    },


    "Mild DR": {
        "why": "Early diabetic retinal changes may be present. Small blood vessel abnormalities can occur due to long-term effects of diabetes.",
        "risk": "Possible factors include uncontrolled blood sugar, high blood pressure, and long duration of diabetes.",
        "action": "• Improve glucose control\n• Monitor blood pressure\n• Follow healthy lifestyle habits\n• Avoid smoking",
        "checkup": "Eye examination every 6-12 months"
    },


    "Moderate DR": {
        "why": "The AI detected retinal patterns associated with moderate diabetic damage. These changes may indicate progression of diabetic retinopathy.",
        "risk": "Possible contributing factors include poor glucose control, hypertension, high cholesterol, and diabetes duration.",
        "action": "• Consult an ophthalmologist\n• Regular retinal imaging\n• Strict diabetes management\n• Control blood pressure and cholesterol",
        "checkup": "Eye examination every 3-6 months"
    },


    "Severe DR": {
        "why": "The model detected patterns associated with advanced retinal changes that may increase the risk of vision problems.",
        "risk": "Long-term diabetes, poor sugar control, hypertension, and delayed screening may contribute.",
        "action": "• Immediate ophthalmologist consultation\n• Retina evaluation recommended\n• Strict diabetes management",
        "checkup": "Eye examination every 1-3 months"
    },


    "Proliferative DR": {
        "why": "The AI detected patterns associated with severe diabetic retinal damage that can threaten vision.",
        "risk": "Advanced diabetes duration, uncontrolled glucose, and delayed treatment can increase risk.",
        "action": "• Urgent ophthalmologist consultation\n• Retina specialist evaluation\n• Follow medical treatment plan",
        "checkup": "Immediate medical evaluation recommended"
    }

}



# Grad-CAM
gradcam = GradCAM(
    model,
    model.resnet.layer4[-1]
)



def predict_image(path):

    original_image = Image.open(path).convert("RGB")


    image = val_transform(original_image)

    image = image.unsqueeze(0).to(device)


    with torch.no_grad():

        output = model(image)

        probability = torch.softmax(
            output,
            dim=1
        )

        confidence, prediction = torch.max(
            probability,
            1
        )


    class_id = prediction.item()

    result_class = classes[class_id]


    # Generate Grad-CAM
    cam = gradcam.generate(
        image,
        class_id
    )


    results_folder = os.path.join(
        os.path.dirname(__file__),
        "static",
        "results"
    )

    os.makedirs(
        results_folder,
        exist_ok=True
    )


    heatmap_path = os.path.join(
        results_folder,
        "heatmap.png"
    )


    create_heatmap(
        path,
        cam,
        heatmap_path
    )


    info = medical_info[result_class]


    return {

        "class": result_class,

        "confidence":
        round(
            confidence.item() * 100,
            2
        ),

        "heatmap":
        "results/heatmap.png",

        "why":
        info["why"],

        "risk":
        info["risk"],

        "action":
        info["action"],

        "checkup":
        info["checkup"],

        "xai":
        "Grad-CAM highlights the retinal regions that influenced the AI decision and improves model transparency."
    }