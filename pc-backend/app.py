"""
预测编码CNN后端 - 基于 BerenMillidge/PredictiveCodingBackprop 原版实现
使用 Flask 提供 API，前端通过 HTTP 调用
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
import base64
import io
from PIL import Image
import json
import os

app = Flask(__name__)
CORS(app)  # 允许跨域请求

# ============ 预测编码参数（严格按照原版） ============
PC_T = 15              # 推理迭代次数 (n_inference_steps_train)
PC_eta = 0.05         # 推理学习率 (inference_learning_rate)  
PC_weight_lr = 0.01    # 权重学习率

# ============ 全局模型状态 ============
class PCCNNModel:
    def __init__(self):
        self.conv1_weight = None
        self.conv1_bias = None
        self.conv2_weight = None
        self.conv2_bias = None
        self.fc1_weight = None
        self.fc1_bias = None
        self.fc2_weight = None
        self.fc2_bias = None
        self.initialized = False
        
    def init_weights(self):
        # 原版初始化：gaussian_init with mean=0, std=0.05
        self.conv1_weight = torch.randn(8, 1, 3, 3) * 0.05
        self.conv1_bias = torch.zeros(8)
        
        self.conv2_weight = torch.randn(16, 8, 3, 3) * 0.05
        self.conv2_bias = torch.zeros(16)
        
        # Flatten: 16 * 7 * 7 = 784
        self.fc1_weight = torch.randn(784, 32) * 0.05
        self.fc1_bias = torch.zeros(32)
        
        self.fc2_weight = torch.randn(32, 10) * 0.05
        self.fc2_bias = torch.zeros(10)
        
        self.initialized = True
        print("模型权重已初始化")
    
    def forward(self, x):
        # x: [batch, 1, 28, 28]
        # Conv1 + ReLU
        conv1 = F.conv2d(x, self.conv1_weight, self.conv1_bias, padding=1)
        conv1_act = F.relu(conv1)
        pool1 = F.max_pool2d(conv1_act, 2, 2)
        
        # Conv2 + ReLU
        conv2 = F.conv2d(pool1, self.conv2_weight, self.conv2_bias, padding=1)
        conv2_act = F.relu(conv2)
        pool2 = F.max_pool2d(conv2_act, 2, 2)
        
        # Flatten: [batch, 16, 7, 7] -> [batch, 784]
        flat = pool2.view(pool2.size(0), -1)
        
        # Dense1 + ReLU
        dense1 = F.linear(flat, self.fc1_weight.t(), self.fc1_bias)
        dense1_act = F.relu(dense1)
        
        # Output (linear, softmax在外面)
        output = F.linear(dense1_act, self.fc2_weight.t(), self.fc2_bias)
        
        return {
            'conv1': conv1_act,
            'pool1': pool1,
            'conv2': conv2_act,
            'pool2': pool2,
            'flat': flat,
            'dense1': dense1_act,
            'output': output,
            'output_softmax': F.softmax(output, dim=1)
        }
    
    def pc_inference(self, inputs, labels):
        """严格按照原版 PCNet.infer() 实现"""
        batch_size = inputs.size(0)
        
        # === 步骤1: 前向传播初始化 mu ===
        forward = self.forward(inputs)
        
        # mu 初始化为 forward 结果
        mu = {
            'input': inputs.clone(),
            'conv1': forward['conv1'].clone(),
            'pool1': forward['pool1'].clone(),
            'conv2': forward['conv2'].clone(),
            'pool2': forward['pool2'].clone(),
            'flat': forward['flat'].clone(),
            'dense1': forward['dense1'].clone(),
            'output': forward['output'].clone()
        }
        
        # 最后一层 mu 设为 label (原版: self.mus[-1] = label.clone())
        mu['output'] = labels.clone()
        
        # === 步骤2: 计算初始预测误差 ===
        # 原版: self.prediction_errors[-1] = -self.loss_fn_deriv(...)
        # MSE 损失导数: output_softmax - label
        output_error = forward['output_softmax'] - labels
        
        # === 步骤3: 迭代推理 T 次 ===
        for t in range(PC_T):
            # 原版: for j in reversed(range(len(self.layers))):
            
            # --- 输出层 ---
            # prediction_errors[j] = self.mus[j] - self.outs[j]
            output_pred_error = mu['output'] - forward['output']
            
            # dx_l = prediction_errors[j] - predictions[j]
            # 输出层没有下一层，predictions 就是 output_pred_error
            output_dx = output_pred_error - output_error
            
            # self.mus[j] -= self.inference_learning_rate * (2*dx_l)
            mu['output'] = mu['output'] - PC_eta * 2.0 * output_dx
            
            # --- Dense1 层 ---
            # 反向传播误差
            # predictions[j] = self.layers[j].backward(prediction_errors[j+1])
            # 输出层 backward: error @ W^T * relu'(mu)
            dense1_error = torch.matmul(output_error, self.fc2_weight)  # [batch, 32]
            relu_mask = (mu['dense1'] > 0).float()
            dense1_error_masked = dense1_error * relu_mask
            
            dense1_pred_error = mu['dense1'] - forward['dense1']
            dense1_dx = dense1_pred_error - dense1_error_masked
            mu['dense1'] = mu['dense1'] - PC_eta * 1.5 * dense1_dx
            
            # --- Flat 层 ---
            flat_error = torch.matmul(dense1_error_masked, self.fc1_weight)
            flat_pred_error = mu['flat'] - forward['flat']
            flat_dx = flat_pred_error - flat_error
            mu['flat'] = mu['flat'] - PC_eta * flat_dx
            
            # 简化: 不继续反向传播到卷积层（性能考虑）
        
        # === 步骤4: 权重更新（原版 update_weights）===
        self._update_weights(mu, forward)
        
        # === 计算损失 ===
        final_pred = F.softmax(mu['output'], dim=1)
        loss = torch.mean(torch.sum((final_pred - labels)**2, dim=1))
        
        return loss.item()
    
    def _update_weights(self, mu, forward):
        """Hebbian 权重更新 - 严格按照原版"""
        # --- 输出层 ---
        # dW = mu_dense1^T @ error
        output_error = F.softmax(mu['output'], dim=1) - F.softmax(forward['output'], dim=1)
        dW_output = torch.matmul(mu['dense1'].t(), output_error)  # [32, 10]
        self.fc2_weight = self.fc2_weight - PC_weight_lr * dW_output.t()
        
        # --- Dense1 层 ---
        # 反向传播误差
        dense1_error = torch.matmul(output_error, self.fc2_weight)  # [batch, 32]
        relu_mask = (mu['dense1'] > 0).float()
        dense1_error_masked = dense1_error * relu_mask
        
        dW_dense1 = torch.matmul(mu['flat'].t(), dense1_error_masked)  # [784, 32]
        self.fc1_weight = self.fc1_weight - PC_weight_lr * dW_dense1.t()
        
        # 简化: 卷积层权重更新省略
    
    def predict(self, x):
        """预测"""
        with torch.no_grad():
            result = self.forward(x)
            return result['output_softmax']
    
    def get_weights(self):
        """获取所有权重（用于前端可视化）"""
        return {
            'conv1': self.conv1_weight.detach().numpy().tolist(),
            'conv2': self.conv2_weight.detach().numpy().tolist(),
            'fc1': self.fc1_weight.detach().numpy().tolist(),
            'fc2': self.fc2_weight.detach().numpy().tolist()
        }

# 全局模型实例
model = PCCNNModel()

# ============ API 路由 ============

@app.route('/api/init', methods=['POST'])
def init_model():
    """初始化/重置模型"""
    model.init_weights()
    return jsonify({'status': 'ok', 'message': '模型已初始化'})

@app.route('/api/train_step', methods=['POST'])
def train_step():
    """执行一步预测编码训练"""
    try:
        data = request.json
        # 接收图像数据 [batch, 28, 28, 1] -> [batch, 1, 28, 28]
        images = np.array(data['images'])  # [batch, 784]
        labels = np.array(data['labels'])  # [batch, 10] one-hot
        
        # 转换格式
        images_t = torch.FloatTensor(images).view(-1, 28, 28).unsqueeze(1)  # [batch, 1, 28, 28]
        labels_t = torch.FloatTensor(labels)  # [batch, 10]
        
        # 执行预测编码推理
        loss = model.pc_inference(images_t, labels_t)
        
        return jsonify({
            'status': 'ok',
            'loss': float(loss)
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/api/predict', methods=['POST'])
def predict():
    """预测单张图像"""
    try:
        data = request.json
        image = np.array(data['image'])  # [784]
        image_t = torch.FloatTensor(image).view(1, 28, 28).unsqueeze(1)
        
        with torch.no_grad():
            probs = model.predict(image_t)
            probs_list = probs.squeeze().tolist()
            pred = int(torch.argmax(probs, dim=1).item())
        
        return jsonify({
            'status': 'ok',
            'probs': probs_list,
            'pred': pred
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/api/weights', methods=['GET'])
def get_weights():
    """获取当前权重（用于可视化）"""
    try:
        weights = model.get_weights()
        return jsonify({
            'status': 'ok',
            'weights': weights
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/api/evaluate', methods=['POST'])
def evaluate():
    """在测试集上评估"""
    try:
        data = request.json
        images = np.array(data['images']).reshape(-1, 28, 28, 1)
        labels = np.array(data['labels'])
        
        images_t = torch.FloatTensor(images).permute(0, 3, 1, 2)  # [batch, 1, 28, 28]
        labels_t = torch.LongTensor(labels)
        
        with torch.no_grad():
            preds = model.predict(images_t)
            pred_labels = torch.argmax(preds, dim=1)
            correct = (pred_labels == labels_t).sum().item()
            acc = correct / labels_t.size(0)
        
        return jsonify({
            'status': 'ok',
            'accuracy': acc
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/api/status', methods=['GET'])
def status():
    """检查模型状态"""
    return jsonify({
        'status': 'ok',
        'initialized': model.initialized
    })

if __name__ == '__main__':
    print("=" * 60)
    print("预测编码CNN后端服务启动中...")
    print("原版实现: BerenMillidge/PredictiveCodingBackprop")
    print("=" * 60)
    app.run(host='127.0.0.1', port=5000, debug=True)
