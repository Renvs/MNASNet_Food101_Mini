import torch 
import gradio as gr
import model

from pathlib import Path
from typing import Tuple, Dict, List
from PIL import Image
from timeit import default_timer as timer

device = 'cuda' if torch.cuda.is_available() else 'cpu'

classes = ['pizza', 'steak', 'sushi']

examples_path = Path("examples").glob("*")
examples_list = [str(examples) for examples in examples_path] 

def prediction(image, classes: int) -> Tuple[Dict, float]:

    if image is None:
        return None, None
    
    models = model.MNASNet_0_5(classes=classes, weights='MNAS Net 0_5.pt')[0]
    transforms = model.MNASNet_0_5(classes=classes, weights='MNAS Net 0_5.pt')[1]

    start_time = timer()

    with torch.inference_mode():

        image_transforms = transforms(image).unsqueeze(0)
        logit = models(image_transforms.to(device))
        preds = torch.softmax(logit, dim=1)

    end_time = timer()
    total_time = round(end_time - start_time, 3)

    prediction = {
        classes[i] : float(preds[0][i]) for i in range(len(classes))
    }

    return prediction, total_time

def gradio_interface(classes: List[str]) -> None:

    title = "Image Classification with MNASNet 0.5"
    description = "Upload an image to classify it using a pre-trained MNASNet 0.5 model."
    
    def wrapper(image):
        return prediction(image, classes=len(classes))

    with gr.Blocks() as demo:
        gr.Markdown(f"# {title}")
        gr.Markdown(description)

        with gr.Row():
            with gr.Column():
                image_input = gr.Image(type="pil", label="Upload Image")
                classify_button = gr.Button("Classify Image")
            with gr.Column():
                output = gr.Label(num_top_classes=5, label="Predictions")
                inference_time = gr.Textbox(label="Inference Time (seconds)")

        if examples_list:
            gr.Examples(
                examples = examples_list,
                inputs = image_input,
                label = 'Examples Images'
            )

        classify_button.click(
            fn=wrapper,
            inputs=image_input,
            outputs=[output, inference_time]
        )

    demo.launch()