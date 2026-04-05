from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
from PIL import Image
from torchvision import transforms
import os
import warnings

warnings.filterwarnings("ignore")

app = Flask(__name__)
CORS(app)

@app.after_request
def add_header(response):
    response.headers['ngrok-skip-browser-warning'] = 'true'
    return response

DEVICE = torch.device("cpu")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 加载模型
try:
    model = torch.load("mushroom_model.pth", map_location=DEVICE, weights_only=False)
    class_names = torch.load("mushroom_classes.pth")
    toxicity_map = torch.load("mushroom_toxicity.pth")
    model.eval()
except:
    model = None

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    ToTensor(),
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def get_desc(name, tox):
    try:
        with open(f"mushroom_data/{tox}/{name}/{name}.txt","r",encoding="utf-8") as f:
            return f.read()
    except:
        return "无描述"

@app.route('/recognize', methods=['POST'])
def recognize():
    if model is None:
        return jsonify({"code":500,"error":"模型未加载"})
    file = request.files['image']
    img = Image.open(file).convert('RGB')
    x = transform(img).unsqueeze(0)
    with torch.no_grad():
        out = model(x)
        conf, pred = torch.max(torch.softmax(out,1),1)
    name = class_names[pred.item()]
    tox = toxicity_map[name]
    c = round(conf.item()*100,2)
    desc = get_desc(name,tox)
    return jsonify(code=200,name=name,toxicity=tox,confidence=c,desc=desc)

@app.route('/')
def index():
    return "蘑菇识别API运行成功！"

if __name__ == '__main__':
    app.run()