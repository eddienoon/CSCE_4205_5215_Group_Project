# python file for the written logistic regression

import torch.nn as nn


class LogisticRegression(nn.Module):
    def __init__(self, input_dims, num_classes):
        super().__init__()
        self.linear = nn.Linear(input_dims, num_classes)

    def forward(self, x):
        return self.linear(x)
        # no softmax before return b/c we use a CrossEntropyLoss criterion
