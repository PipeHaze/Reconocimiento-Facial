import cv2
from deepface import DeepFace

# Cascadas
faceCascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
eyeCascade = cv2.CascadeClassifier("haarcascade_eye.xml")
noseCascade = cv2.CascadeClassifier("Nariz.xml")
mouthCascade = cv2.CascadeClassifier("Mouth.xml")

video = cv2.VideoCapture(0)

while True:
    ret, frame = video.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # --- Múltiples caras
    faces = faceCascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=6,
        minSize=(70, 70)
    )

    # DeepFace emociones
    try:
        analysis = DeepFace.analyze(
            frame,
            actions=['emotion'],
            enforce_detection=False,
            detector_backend='opencv'
        )
    except:
        analysis = []

    if isinstance(analysis, dict):
        analysis = [analysis]

    for (x, y, w, h) in faces:

        cv2.rectangle(frame, (x, y), (x+w, y+h), (255,0,0), 2)

        face_gray = gray[y:y+h, x:x+w]
        face_color = frame[y:y+h, x:x+w]

        # ====== OJOS (0% a 55%)
        eye_top = 0
        eye_bottom = int(h * 0.55)

        eye_gray = face_gray[eye_top:eye_bottom, :]
        eye_color = face_color[eye_top:eye_bottom, :]

        eyes = eyeCascade.detectMultiScale(
            eye_gray,
            scaleFactor=1.1,
            minNeighbors=6,
            minSize=(20, 20)
        )

        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(eye_color, (ex, ey), (ex+ew, ey+eh), (0,0,255), 2)
            cv2.putText(eye_color, "Ojos", (ex, ey-2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)

        # ====== NARIZ (35% a 70%)
        nose_top = int(h * 0.35)
        nose_bottom = int(h * 0.70)

        nose_gray = face_gray[nose_top:nose_bottom, :]
        nose_color = face_color[nose_top:nose_bottom, :]

        nose = noseCascade.detectMultiScale(
            nose_gray,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(20, 20)
        )

        for (nx, ny, nw, nh) in nose:
            cv2.rectangle(nose_color, (nx, ny), (nx+nw, ny+nh), (0,255,0), 2)
            cv2.putText(nose_color, "Nariz", (nx, ny-2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

        # ====== BOCA (60% a 100%)
        mouth_top = int(h * 0.60)
        mouth_bottom = h

        mouth_gray = face_gray[mouth_top:mouth_bottom, :]
        mouth_color = face_color[mouth_top:mouth_bottom, :]

        mouth = mouthCascade.detectMultiScale(
            mouth_gray,
            scaleFactor=1.1,
            minNeighbors=10,
            minSize=(30, 30)
        )

        for (mx, my, mw, mh) in mouth:
            cv2.rectangle(mouth_color, (mx, my), (mx+mw, my+mh), (255,255,255), 2)
            cv2.putText(mouth_color, "Boca", (mx, my-2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

        # ====== EMOCIONES por cara
        emotion = "?"

        for r in analysis:
            rx, ry, rw, rh = r['region']['x'], r['region']['y'], r['region']['w'], r['region']['h']

            if x < rx < x+w and y < ry < y+h:
                emotion = r['dominant_emotion']
                break

        cv2.putText(frame, emotion, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

    cv2.imshow("Deteccion completa + emociones", frame)

    if cv2.waitKey(1) & 0xFF == ord('g'):
        break

video.release()
cv2.destroyAllWindows()
