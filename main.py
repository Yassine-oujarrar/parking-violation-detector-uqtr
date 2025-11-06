import cv2 as cv
import pandas as pd
from pytesseract import pytesseract
from ultralytics import YOLO
from datetime import datetime
import easyocr

# prend une vidéo, lui donne les proportions 1920x1080
def resizeFunc(video, newWidth=1920, newHeight=1080):
    # prendre les dimensions de la vid
    currentHeight, currentWidth = video.shape[:2]
    currentAspectRatio = currentWidth / currentHeight
    targetAspectRatio = newWidth / newHeight
    # si la vid est trop large, couper les rebords horizontaux
    if currentAspectRatio > targetAspectRatio:
        cropWidth = int(currentHeight * targetAspectRatio)
        xStart = (currentWidth - cropWidth) // 2
        croppedVid = video[:, xStart:xStart + cropWidth]

     # si trop haute (ou just correcte), couper vertical
    else:
        cropHeight = int(currentWidth / targetAspectRatio)
        yStart = (currentHeight - cropHeight) // 2
        croppedVid = video[yStart:yStart + cropHeight, :]
    # les proportions sont correctes, mais il faut changer la taille absolue vers 1920x1080
    resizedVid = cv.resize(croppedVid, (newWidth, newHeight), interpolation=cv.INTER_AREA)
    return resizedVid

# prend le logo puis avec un maximum de 10 pixel
def resizeLogo(logo, max_size=100):
    h, w = logo.shape[:2] # on recupere la hauteur (h) et largeur (w) de l'image
    scale = max_size / max(h, w)# on calcule le facteur d'échelle
    return cv.resize(logo, (int(w * scale), int(h * scale)), interpolation=cv.INTER_AREA)#ici on redimentionne l'image en multipliant ces dimension avec le fscale

def overlay_logo(frame, logo, position=(10, 10)):
    h_logo, w_logo = logo.shape[:2]
    x, y = frame.shape[1] - w_logo - position[0], position[1]# on calcule les cordonnées pour avoir le logo dans le coin supérieur droit
    # ici on fais la séparation des canaux, bgr prend les 3 premiers canaux
    bgr_logo = logo[:, :, :3]
    alpha_channel = (logo[:, :, 3] / 255.0) * 0.6 #ici on prend juste le canal 3 dans notre cas c'est alpha et on divise sur 255 pour avoir juste les valeurs entre 0 et 1
    #puis on multiplie le tout * 0.6 pour avoir une opacité de 60%

    roi = frame[y:y+h_logo, x:x+w_logo]

    for c in range(3): # appliquer le masque alpha sur les 3 canaux (BGR)
        roi[:, :, c] = roi[:, :, c] * (1 - alpha_channel) + bgr_logo[:, :, c] * alpha_channel

    frame[y:y+h_logo, x:x+w_logo] = roi
    return frame

def overlay_datetime(frame, position=(10, 1050), font_scale=1, color=(0, 255, 0), thickness=2):
    """
    Superpose la date et l'heure sur l'image.

    :param frame: Image sur laquelle ajouter la date et l'heure.
    :param position: Position du texte (coin inférieur gauche).
    :param font_scale: Taille du texte.
    :param color: Couleur du texte.
    :param thickness: Épaisseur du texte.
    :return: Image avec la date et l'heure superposées.
    """
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv.putText(frame, current_time, position, cv.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv.LINE_AA)
    return frame

def charger_plaques_valides(csv_path):
    df = pd.read_csv(csv_path, header=None)
    return set(df[0].str.strip())

def main(path, logo_path):
    capture = cv.VideoCapture(path)
    if not capture.isOpened():
        print("Erreur : Impossible d'ouvrir la vidéo")
        return

    logo = cv.imread(logo_path, cv.IMREAD_UNCHANGED)
    logo = logo[:-300, :, :]  # enlever la partie texte du logo
    if logo is None:
        print("Erreur : Impossible de charger le logo")
        return
    logo = resizeLogo(logo, max_size=100)

    plaques_valides = charger_plaques_valides("authorized_plates.txt")

    model = YOLO('yolov8n.pt')  # pour les véhicules
    plate_model = YOLO('license_plate_detector.pt')
    reader = easyocr.Reader(['en'])

    classes_vehicules = [2, 3, 5, 7]

    # Préparation de l'export vidéo
    fourcc = cv.VideoWriter_fourcc(*'mp4v')
    out = cv.VideoWriter('output_annotated.mp4', fourcc, 30.0, (1920, 1080))

    while capture.isOpened():
        stillPlaying, video = capture.read()
        if not stillPlaying:
            break

        # Détection véhicules
        results = model(video, classes=classes_vehicules)[0]
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv.rectangle(video, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Détection plaques
        plate_results = plate_model(video)[0]
        for plate in plate_results.boxes:
            px1, py1, px2, py2 = map(int, plate.xyxy[0])
            plate_crop = video[py1:py2, px1:px2]
            gray_plate = cv.cvtColor(plate_crop, cv.COLOR_BGR2GRAY)
            blurred_plate = cv.GaussianBlur(gray_plate, (5, 5), 0)
            enhanced_plate = cv.equalizeHist(blurred_plate)
            _, thresholded_plate = cv.threshold(enhanced_plate, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)

            result = reader.readtext(thresholded_plate)
            text = ''.join([d[1] for d in result]).strip()

            # Déterminer couleur et statut
            if text:
                if text in plaques_valides:
                    statut = "vert"
                    color = (0, 255, 0)
                elif len(text) < 4:
                    statut = "orange"
                    color = (0, 165, 255)
                else:
                    statut = "rouge"
                    color = (0, 0, 255)

                cv.rectangle(video, (px1, py1), (px2, py2), color, 2)
                cv.putText(video, f"{text} ({statut})", (px1, py1 - 10), cv.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # Affichage final
        resizedVid = resizeFunc(video)
        resizedVid = overlay_datetime(resizedVid)
        resizedVid = overlay_logo(resizedVid, logo)

        out.write(resizedVid)
        cv.imshow('Vidéo avec détection', resizedVid)

        if cv.waitKey(25) & 0xFF == ord('q'):
            break

    capture.release()
    out.release()
    cv.destroyAllWindows()

if __name__ == "__main__":
    logo_path = "UQTR.png"
    path = "0407.mp4"
    main(path, logo_path)
