import torch
import torch.nn as nn


class CRNN(nn.Module):
    def __init__(self, num_classes: int, img_height: int = 64):
        super().__init__()

        # CNN — извлекает визуальные признаки
        self.cnn = nn.Sequential(
            # Блок 1
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),          # H/2, W/2

            # Блок 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),          # H/4, W/4

            # Блок 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            # Блок 4
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),               # H/8, W/4

            # Блок 5
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),

            # Блок 6
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),               # H/16, W/4

            # Блок 7 — сжимаем высоту до 1
            nn.Conv2d(512, 512, kernel_size=(img_height // 16, 1)),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),                         # [B, 512, 1, W]
        )

        # RNN — читает признаки как последовательность
        self.rnn = nn.Sequential(
            BidirectionalLSTM(512, 256, 256),
            BidirectionalLSTM(256, 256, num_classes),
        )

    def forward(self, x):
        # x: [B, 1, H, W]
        features = self.cnn(x)                  # [B, 512, 1, W]
        features = features.squeeze(2)          # [B, 512, W]
        features = features.permute(2, 0, 1)    # [W, B, 512] — seq_len first для RNN
        output = self.rnn(features)             # [W, B, num_classes]
        return output


class BidirectionalLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, bidirectional=True, batch_first=False)
        self.fc = nn.Linear(hidden_size * 2, output_size)

    def forward(self, x):
        output, _ = self.lstm(x)        # [T, B, hidden*2]
        output = self.fc(output)        # [T, B, output_size]
        return output
