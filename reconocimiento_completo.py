import cv2

# Cargar cascadas
faceCascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
eyeCascade = cv2.CascadeClassifier("haarcascade_eye.xml")
noseCascade = cv2.CascadeClassifier("Nariz.xml")
mouthCascade = cv2.CascadeClassifier("Mouth.xml")

# Abrir cámara
video_capture = cv2.VideoCapture(0)

while True:
    ret, frame = video_capture.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detectar múltiples caras
    faces = faceCascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255,0,0), 2)

        face_gray = gray[y:y+h, x:x+w]
        face_color = frame[y:y+h, x:x+w]

        # ---- ZONA OJOS (0-55%)
        eye_zone_gray = face_gray[0:int(h*0.55), :]
        eye_zone_color = face_color[0:int(h*0.55), :]

        eyes = eyeCascade.detectMultiScale(
            eye_zone_gray,
            scaleFactor=1.1,
            minNeighbors=6,   # antes 14 (muy alto)
            minSize=(20, 20)  # evita detecciones falsas pequeñas
        )

        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(eye_zone_color, (ex, ey), (ex+ew, ey+eh), (0,0,255), 2)
            cv2.putText(eye_zone_color, "Ojos", (ex, ey-2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)

        # ---- ZONA NARIZ (35%-70%)
        nose_zone_gray = face_gray[int(h*0.35):int(h*0.70), :]
        nose_zone_color = face_color[int(h*0.35):int(h*0.70), :]

        nose = noseCascade.detectMultiScale(
            nose_zone_gray,
            1.1,
            4
        )
        for (nx, ny, nw, nh) in nose:
            cv2.rectangle(nose_zone_color, (nx, ny), (nx+nw, ny+nh), (0,255,0), 2)
            cv2.putText(nose_zone_color, "Nariz", (nx, ny-2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

        # ---- ZONA BOCA (60%-100%)
        mouth_zone_gray = face_gray[int(h*0.60):h, :]
        mouth_zone_color = face_color[int(h*0.60):h, :]

        mouth = mouthCascade.detectMultiScale(
            mouth_zone_gray,
            1.1,
            12  # antes 15, también era alto
        )
        for (mx, my, mw, mh) in mouth:
            cv2.rectangle(mouth_zone_color, (mx, my), (mx+mw, my+mh), (255,255,255), 2)
            cv2.putText(mouth_zone_color, "Boca", (mx, my-2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

    cv2.imshow("Deteccion de Rostro Completa (Multi-Persona)", frame)

    if cv2.waitKey(1) & 0xFF == ord('g'):
        break

video_capture.release()
cv2.destroyAllWindows()
