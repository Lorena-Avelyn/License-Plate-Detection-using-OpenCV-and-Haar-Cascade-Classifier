# License Plate Detection using OpenCV and Haar Cascade Classifier

## PROGRAM:

```python
import cv2
import matplotlib.pyplot as plt
import os
import urllib.request

image_path = 'Ip2.jpg'  # Change this to your image filename
image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError("Image not found. Please check the 'image_path' variable.")

plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis('off')
plt.show()

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

plt.imshow(gray, cmap='gray')
plt.title("Grayscale Image")
plt.axis('off')
plt.show()

blurred = cv2.GaussianBlur(gray, (5, 5), 0)

# Histogram Equalization for better contrast
equalized = cv2.equalizeHist(blurred)

plt.imshow(equalized, cmap='gray')
plt.title("Preprocessed Image (Blur + Equalized)")
plt.axis('off')
plt.show()

cascade_path = 'haarcascade_frontalface_default.xml'

if not os.path.exists(cascade_path):
    print("Cascade file not found. Downloading...")
    url = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
    urllib.request.urlretrieve(url, cascade_path)
    print("Cascade file downloaded successfully!")

face_cascade = cv2.CascadeClassifier(cascade_path)

faces = face_cascade.detectMultiScale(
    equalized,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(30, 30)
)

print(f"Total Faces Detected: {len(faces)}")

output = image.copy()
save_dir = "Detected_Faces"
os.makedirs(save_dir, exist_ok=True)

for i, (x, y, w, h) in enumerate(faces):
    cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 3)

    face_crop = image[y:y+h, x:x+w]
    save_path = f"{save_dir}/face_{i+1}.jpg"
    cv2.imwrite(save_path, face_crop)

if len(faces) > 0:
    print(f"{len(faces)} face(s) saved in '{save_dir}' folder.")
else:
    print("No faces detected. Try adjusting parameters or using a clearer image.")

plt.imshow(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
plt.title("Detected Faces")
plt.axis('off')
plt.show()
```

## OUTPUT:

### Original Image

<img width="647" height="533" alt="Screenshot 2026-12-19 222613" src="https://github.com/user-attachments/assets/ee179e3a-b78c-4381-a7b9-cafd4fbea367" />

### Grayscale Image

<img width="652" height="533" alt="Screenshot 2026-12-19 222703" src="https://github.com/user-attachments/assets/734e292e-232e-474e-b328-eee7f694be43" />


### Preprocessed Image

<img width="606" height="533" alt="Screenshot 2026-12-19 222811" src="https://github.com/user-attachments/assets/61761675-15d0-42fa-a92c-450fd98cb96e" />


### Detected Faces

<img width="627" height="533" alt="Screenshot 2026-12-19 222900" src="https://github.com/user-attachments/assets/4078e229-7a53-4538-955d-732bf388edad" />



## RESULT:

Thus, the program was executed successfully and the faces were detected and saved in the specified folder.
