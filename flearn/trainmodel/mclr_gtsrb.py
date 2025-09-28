# flearn/models/mclr_gtsrb.py
import torch.nn as nn

class MclrGTSRB(nn.Module):
    """Multinomial Logistic Regression for GTSRB (3*32*32 -> 43)."""
    def __init__(self, num_classes: int = 43, in_chw=(3, 32, 32)):
        super().__init__()
        c, h, w = in_chw
        self.classifier = nn.Linear(c*h*w, num_classes, bias=True)

    def forward(self, x):
        return self.classifier(x.view(x.size(0), -1))
