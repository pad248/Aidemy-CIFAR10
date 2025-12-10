import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import pandas as pd

# 1. ネットワークの定義 (学習コードと同じものをここに書く必要があります)
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 16 * 5 * 5)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# クラス名（CIFAR-10のラベル）
classes = ('plane', 'car', 'bird', 'cat',
           'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

# 2. アプリのレイアウト
st.title("画像判別アプリ (CIFAR-10)")
st.write("画像をアップロードすると、AIが何が写っているか予測します。")

# 3. モデルの読み込み関数 (キャッシュを使って高速化)
@st.cache_resource
def load_model():
    model = Net()
    # 保存した重みファイルを読み込む (CPUで動かす設定)
    model.load_state_dict(torch.load("cifar_net.pth", map_location=torch.device('cpu')))
    model.eval() # 推論モードに設定
    return model

# モデルをロード
try:
    net = load_model()
    st.success("モデルの読み込みに成功しました！")
except FileNotFoundError:
    st.error("モデルファイル(cifar_net.pth)が見つかりません。同じフォルダに置いてください。")
    st.stop()

# 4. 画像アップロード機能
uploaded_file = st.file_uploader("画像をアップロードしてください", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    # 画像を表示
    image = Image.open(uploaded_file)
    st.image(image, caption='アップロードされた画像')

    # 5. 画像の前処理
    # モデルは32x32の画像で学習しているため、入力画像もそれに合わせる必要がある
    transform = transforms.Compose([
        transforms.Resize((32, 32)),     # サイズを32x32にリサイズ
        transforms.ToTensor(),           # Tensor形式に変換
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) # 正規化
    ])
    
    # 予測ボタン
    if st.button("予測する"):
        # 前処理を適用
        img_tensor = transform(image)
        # バッチ次元を追加 ( [3, 32, 32] -> [1, 3, 32, 32] )
        img_tensor = img_tensor.unsqueeze(0)

        # 予測実行
        with torch.no_grad():
            outputs = net(img_tensor)
            _, predicted = torch.max(outputs, 1)
            
            # 結果の表示
            prediction_label = classes[predicted.item()]
            
            st.header(f"予測結果: {prediction_label}")
            
            # 確率（確信度）を表示したい場合の追加コード
            probabilities = F.softmax(outputs, dim=1)[0] * 100
            st.subheader("確信度:")
            prob_df = {
                "Class": classes,
                "Probability (%)": probabilities.numpy()
            }
            st.bar_chart(pd.DataFrame(prob_df).set_index("Class"))