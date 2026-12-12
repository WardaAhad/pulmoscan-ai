import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image

class XRayDenseNet121(nn.Module):
    def __init__(self, num_classes=2):
        super(XRayDenseNet121, self).__init__()
        self.densenet = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        num_ftrs = self.densenet.classifier.in_features
        self.densenet.classifier = nn.Linear(num_ftrs, num_classes)

    def forward(self, x):
        return self.densenet(x)

    def get_target_layer(self):
        return self.densenet.features.denseblock4


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.last_output = None

        # Register forward and backward hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output.clone().detach()

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].clone().detach()

    def generate(self, input_tensor, target_class=None):
        self.model.eval()
        self.model.zero_grad()

        # Forward pass
        output = self.model(input_tensor)
        self.last_output = output.detach()

        if target_class is None:
            target_class = torch.argmax(output, dim=1).item()

        # Target score for backpropagation
        score = output[0, target_class]
        score.backward()

        # Compute weights via Global Average Pooling of gradients
        gradients = self.gradients.cpu().data.numpy()[0]          # [C, H, W]
        activations = self.activations.cpu().data.numpy()[0]      # [C, H, W]

        weights = np.mean(gradients, axis=(1, 2))                # [C]
        cam = np.zeros(activations.shape[1:], dtype=np.float32)   # [H, W]

        for i, w in enumerate(weights):
            cam += w * activations[i]

        # Apply ReLU to retain positive activations
        cam = np.maximum(cam, 0)
        
        if np.max(cam) > 0:
            cam = cam / np.max(cam)  # Normalize between 0 and 1
        else:
            cam = np.zeros_like(cam)

        return cam, target_class


class CVModelPredictor:
    def __init__(self, model_path="model/xray_densenet121.pth"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = XRayDenseNet121(num_classes=2)
        
        # Load weights if available
        self.is_custom_trained = False
        if os.path.exists(model_path):
            try:
                state_dict = torch.load(model_path, map_location=self.device, weights_only=True)
                self.model.load_state_dict(state_dict)
                self.is_custom_trained = True
                print(f"[cv_model] Successfully loaded DenseNet-121 trained weights from {model_path}")
            except Exception as e:
                print(f"[cv_model] Warning: Failed to load {model_path} ({e}). Using pretrained base DenseNet-121.")
        else:
            print(f"[cv_model] Note: Custom weights file '{model_path}' not found. Operating with base pretrained DenseNet-121.")

        self.model.to(self.device)
        self.labels = ["NORMAL", "PNEUMONIA"]

        # Image Preprocessing Pipeline
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        # Initialize GradCAM helper with denseblock4 target layer
        self.grad_cam = GradCAM(self.model, self.model.get_target_layer())

    def predict(self, image_path, output_heatmap_path=None):
        """
        Analyzes a chest X-ray image with DenseNet-121, computes classification probabilities,
        and generates a Grad-CAM visual heatmap overlay of pathology regions.
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found at: {image_path}")

        try:
            # Load image once via Pillow and convert to 3-channel RGB/BGR for consistent OpenCV overlay
            with Image.open(image_path) as img:
                pil_image = img.convert("RGB")

            raw_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
            orig_h, orig_w, _ = raw_image.shape

            input_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
            input_tensor.requires_grad = True

            # Compute Grad-CAM (also populates self.grad_cam.last_output)
            cam_map, predicted_idx = self.grad_cam.generate(input_tensor)

            probabilities = torch.softmax(self.grad_cam.last_output, dim=1)[0]
            prob_normal = round(probabilities[0].item() * 100, 2)
            prob_pneumonia = round(probabilities[1].item() * 100, 2)
            predicted_label = self.labels[predicted_idx]
            confidence_percent = round(probabilities[predicted_idx].item() * 100, 2)

            heatmap_saved_path = None
            if output_heatmap_path:
                cam_resized = cv2.resize(cam_map, (orig_w, orig_h))
                cam_uint8 = np.uint8(255 * cam_resized)
                color_heatmap = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
                overlay = cv2.addWeighted(raw_image, 0.6, color_heatmap, 0.4, 0)

                out_dir = os.path.dirname(output_heatmap_path)
                if out_dir:
                    os.makedirs(out_dir, exist_ok=True)
                cv2.imwrite(output_heatmap_path, overlay)
                heatmap_saved_path = output_heatmap_path

            return {
                "label": predicted_label,
                "confidence": confidence_percent,
                "prob_normal": prob_normal,
                "prob_pneumonia": prob_pneumonia,
                "is_custom_trained": self.is_custom_trained,
                "heatmap_path": heatmap_saved_path
            }

        except Exception as e:
            raise RuntimeError(f"Error processing image in DenseNet-121 prediction: {e}")


# Module-level convenience function
predictor_instance = None

def predict_xray(image_path, output_heatmap_path=None, model_path="model/xray_densenet121.pth"):
    global predictor_instance
    if predictor_instance is None:
        predictor_instance = CVModelPredictor(model_path=model_path)
    return predictor_instance.predict(image_path, output_heatmap_path=output_heatmap_path)
