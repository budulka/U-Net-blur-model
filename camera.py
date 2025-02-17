import cv2
import torch
from torchvision import transforms
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter

class UNet(nn.Module):
   def __init__(self):
       super(UNet, self).__init__()
       self.c1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
       self.c2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
       self.c3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
       self.c4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
       self.c5 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
       self.pool = nn.MaxPool2d(2, 2)
       self.bottleneck = nn.Conv2d(512, 1024, kernel_size=3, padding=1)
       self.up1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
       self.conv_up1 = nn.Conv2d(1024, 512, kernel_size=3, padding=1)
       self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
       self.conv_up2 = nn.Conv2d(512, 256, kernel_size=3, padding=1)
       self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
       self.conv_up3 = nn.Conv2d(256, 128, kernel_size=3, padding=1)
       self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
       self.conv_up4 = nn.Conv2d(128, 64, kernel_size=3, padding=1)
       self.up5 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
       self.conv_up5 = nn.Conv2d(64, 32, kernel_size=3, padding=1)
       self.final_conv = nn.Conv2d(32, 1, kernel_size=1)
       
   def forward(self, x):
       c1 = F.relu(self.c1(x))
       c1p = self.pool(c1)
       c2 = F.relu(self.c2(c1p))
       c2p = self.pool(c2)
       c3 = F.relu(self.c3(c2p))
       c3p = self.pool(c3)
       c4 = F.relu(self.c4(c3p))
       c4p = self.pool(c4)
       c5 = F.relu(self.c5(c4p))
       c5p = self.pool(c5)
       b = F.relu(self.bottleneck(c5p))
       d1 = self.up1(b)
       d1 = torch.cat([d1, c5], dim=1)
       d1 = F.relu(self.conv_up1(d1))
       d2 = self.up2(d1)
       d2 = torch.cat([d2, c4], dim=1)
       d2 = F.relu(self.conv_up2(d2))
       d3 = self.up3(d2)
       d3 = torch.cat([d3, c3], dim=1)
       d3 = F.relu(self.conv_up3(d3))
       d4 = self.up4(d3)
       d4 = torch.cat([d4, c2], dim=1)
       d4 = F.relu(self.conv_up4(d4))
       d5 = self.up5(d4)
       d5 = torch.cat([d5, c1], dim=1)
       d5 = F.relu(self.conv_up5(d5))
       out = self.final_conv(d5)
       return out

model = UNet()
model.load_state_dict(torch.load("mask.pth"))
model.eval()

t = transforms.Compose([
   transforms.Resize((96, 96)),
   transforms.ToTensor(),
   transforms.Normalize(mean=[0.491, 0.467, 0.445], std=[0.237, 0.228, 0.231])
])

cam = cv2.VideoCapture(0)
print(cam.__str__())
frame_counter = 0
frame_skip = 1

while True:
   ret, frame = cam.read()
   if not ret:
       break

   if frame_counter % frame_skip == 0:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        frame_pil = Image.fromarray(frame_rgb)
        original_size = frame_rgb.shape[:2]
    
        input_tensor = t(frame_pil).unsqueeze(0)
        with torch.no_grad():
            output = model(input_tensor)
        
        output_image = torch.sigmoid(output) 
        seg_mask = (output_image.squeeze() < 0.50).cpu().numpy().astype("uint8") * 255
        segmentation_pil = Image.fromarray(seg_mask).convert("L")
        segmentation_pil = segmentation_pil.resize((original_size[1], original_size[0]))
        blurred_im = frame_pil.filter(ImageFilter.GaussianBlur(radius=20))
        composed = Image.composite(blurred_im, frame_pil, segmentation_pil)
        result_cv = cv2.cvtColor(np.array(composed), cv2.COLOR_RGB2BGR)
        cv2.imshow('Model Output', result_cv)
       
   cv2.imshow('Camera', frame)
   if cv2.waitKey(1) == ord('q'):
       break
   frame_counter += 1

cam.release()
cv2.destroyAllWindows()
