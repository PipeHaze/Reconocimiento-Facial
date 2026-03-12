import cv2


def dibujar_limite(img, clasiffier, scaleFactor, minNeighbors, color, text):
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    features = clasiffier.detectMultiScale(gray_img, scaleFactor, minNeighbors)
    coords = []
    for (x, y, w, h) in features:
        cv2.rectangle(img, (x, y), (x + w, y+ h), color, 2)
        cv2.putText(img, text, (x, y-4), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 1, cv2.LINE_AA)
        coords = [x, y, w, h]
    return coords, img

def detect(img, faceCascade, eyeCascade, noseCascade, mouthCascade): #esta funcion hace un callback
    color = {"blue":(255,0,0), "red":(0, 0, 255), "green":(0, 255, 0), "white":(255, 255, 255)}
    coords, img = dibujar_limite(img, faceCascade, 1.1, 10, color['blue'], "Cara")
    
    if len(coords) == 4: #x, y, w, h. por eso el %4
        roi_img = img[coords[1]:coords[1] + coords[3], coords[0]:coords[0] + coords[2]]
        coords =  dibujar_limite(roi_img, eyeCascade, 1.1, 14, color['red'], "Ojos")
        coords =  dibujar_limite(roi_img, noseCascade, 1.1, 4, color['green'], "Nariz")
        coords =  dibujar_limite(roi_img, mouthCascade, 1.1, 20, color['white'], "Boca")
    return img

faceCascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
eyesCascade = cv2.CascadeClassifier("haarcascade_eye.xml")
noseCascade = cv2.CascadeClassifier("Nariz.xml")
mouthCascade = cv2.CascadeClassifier("Mouth.xml")



video_capture = cv2.VideoCapture(0) #con 0 funciona, -1 si es camara x otra app

while True:
    _, img = video_capture.read() #leer la captura de video
    img = detect(img, faceCascade, eyesCascade, noseCascade, mouthCascade)
    cv2.imshow("Deteccion de rostro", img)
    if cv2.waitKey(1) & 0xFF == ord('g'):
        break

video_capture.release()
cv2.destroyAllWindows()