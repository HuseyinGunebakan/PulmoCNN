from pathlib import Path
import gradio as gr
import numpy as np
import tensorflow as tf
from PIL import Image

ROOT = Path(__file__).resolve().parent
model = tf.keras.models.load_model(ROOT / 'pneumonia_cnn.keras', compile=False)
import json
guard_model = tf.keras.models.load_model(ROOT / 'input_guard.keras', compile=False)
guard_threshold = json.loads((ROOT / 'guard_metrics.json').read_text())['threshold']

def classify(image):
    if image is None:
        raise gr.Error('Please upload a JPG, JPEG or PNG image.')
    original = image
    image = image.convert('L').resize((128,128), Image.Resampling.BILINEAR)
    x = np.asarray(image, dtype=np.float32)[None,...,None] / 255.0
    rgb = np.asarray(original.convert('RGB').resize((128,128), Image.Resampling.BILINEAR), dtype=np.float32)/255.
    if np.mean(rgb.max(axis=-1)-rgb.min(axis=-1)) > .06 or np.std(x) < .025:
        return 'Unsupported image — please upload a grayscale chest X-ray', None
    pooled = x.reshape(1,64,2,64,2,1).mean(axis=(2,4))
    score = float(guard_model(pooled, training=False).numpy()[0,0])
    if not np.isfinite(score) or score < guard_threshold:
        return 'Unsupported image — chest X-ray validation failed', None
    p = float(model(x, training=False).numpy()[0,0])
    return ('Pneumonia' if p >= .5 else 'Normal'), {'Normal': 1-p, 'Pneumonia': p}

import inspect

CSS = """
.gradio-container {max-width:1100px!important;margin:auto!important;background:#0b1220!important;color:#eaf1f8!important;}
#pulmo-header {background:linear-gradient(120deg,#132338,#16423e);border:1px solid #34564e;border-radius:18px;padding:26px;margin:10px 0 18px;color:#eaf1f8!important;}
#pulmo-header h1 {font-size:38px;letter-spacing:-1.5px;color:#68e0c4!important;}
#pulmo-header p {color:#b6c8d8!important;}
.pulmo-panel {background:#131e30!important;border:1px solid #26364b!important;border-radius:16px!important;padding:16px!important;}
#run-classify {background:#68e0c4!important;color:#092b2b!important;border:0!important;font-weight:750!important;border-radius:10px!important;}
#reset-image {background:#25364a!important;color:#eaf1f8!important;border:1px solid #43566c!important;border-radius:10px!important;}
#research-note {border:1px solid #69513e;background:#29251f;border-radius:12px;padding:14px;color:#edcfab!important;}
#research-note p {color:#edcfab!important;}
"""
THEME = gr.themes.Base(primary_hue="teal", secondary_hue="slate", neutral_hue="slate")
LAUNCH_STYLE = 'css' in inspect.signature(gr.Blocks.launch).parameters
with gr.Blocks(title='PulmoCNN | X-ray Research Lab', **({} if LAUNCH_STYLE else {'css':CSS,'theme':THEME})) as demo:
    gr.Markdown('**PULMOCNN · DEEP LEARNING · DL3**\n# Chest X-ray classification\nCustom CNN trained from scratch · 128 × 128 grayscale · Binary image classification · Input validation enabled', elem_id='pulmo-header')
    with gr.Row():
        with gr.Column(elem_classes=['pulmo-panel']):
            gr.Markdown('### 01 / Image workspace')
            image = gr.Image(type='pil', image_mode='RGB', label='Upload Chest X-Ray (JPG / JPEG / PNG)', sources=['upload'])
            with gr.Row():
                classify_btn = gr.Button('Classify Image →', variant='primary', elem_id='run-classify')
                clear_btn = gr.Button('Reset', elem_id='reset-image')
        with gr.Column(elem_classes=['pulmo-panel']):
            gr.Markdown('### 02 / Model output')
            category = gr.Textbox(label='Predicted category', interactive=False)
            probabilities = gr.Label(label='Model probability scores', num_top_classes=2)
            gr.Markdown('Model scores are not calibrated clinical probabilities. Threshold: 0.50.')
    classify_btn.click(classify, inputs=image, outputs=[category, probabilities])
    clear_btn.click(lambda: (None, '', None), outputs=[image, category, probabilities], queue=False)
    gr.Markdown('**Academic and research use only.** Not a medical diagnostic tool. Do not upload private or identifiable patient images.', elem_id='research-note')
    if (ROOT / 'metrics.json').exists():
        import json
        m=json.loads((ROOT/'metrics.json').read_text())
        gr.Markdown('### 03 / Independent test-set evaluation\n' + ' | '.join(f'**{label}:** {m[k]:.1%}' for k,label in [('accuracy','Accuracy'),('precision','Precision'),('recall','Sensitivity'),('specificity','Specificity'),('f1','F1')]))
        with gr.Row():
            gr.Image(value=str(ROOT/'training_curves.png'),label='Training and validation',interactive=False)
            gr.Image(value=str(ROOT/'confusion_matrix.png'),label='Confusion matrix',interactive=False)

def launch_pulmo(**kwargs):
    if LAUNCH_STYLE:
        kwargs.update(css=CSS,theme=THEME)
    return demo.launch(**kwargs)

if __name__ == '__main__':
    launch_pulmo()
