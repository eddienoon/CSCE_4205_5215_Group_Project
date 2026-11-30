# python file for the written support vector machine
import torch.nn as nn


class SVM(nn.Module):
    def __init__(self, input_dims, num_classes):
        super().__init__()
        self.linear = nn.Linear(input_dims, num_classes)

    def forward(self, x):
        return self.linear(x)
        # with criterion MultiMarginLoss()
