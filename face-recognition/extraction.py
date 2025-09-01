import cv2
import os
import face_recognition
import numpy as np

chemin = 'captures/'
liste_image = []
list_nom = []

list_fichier = os.listdir(chemin)
# print(list_fichier)

for nom_fichier in list_fichier:
    # Extraction des images
    # print(f'{chemin}{nom_fichier}')
    image = cv2.imread(f'{chemin}{nom_fichier}')
    liste_image.append(image)
    # Extraction des noms
    nom_sans_extan = os.path.splitext(nom_fichier)[0]
    # print(nom_sans_extan)
    list_nom.append(nom_sans_extan)

def extraction(images, noms):
    list_carac = []
    compteur = 0  # CORREGIDO: compteur no estaba inicializado
    for image, nom in zip(images, noms):  # CORREGIDO: era zip(image,noms)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # Detection des visages et extraction
        encodages = face_recognition.face_encodings(image_rgb)
        if len(encodages) > 0:
            encodage = encodages[0]
            print(nom)
            encodage = encodage.tolist() + [nom]
            list_carac.apend(encodage)
        else:
            print(f"[!] Aucun visage détecté dans {nom}")
        compteur += 1
        prog = int(compteur / len(images) * 100)
        print(f'Nom : {nom} ----> Progression : {prog} %')

    array_carac = np.array(list_carac, dtype=object)
    # print(array_carac)
    np.save('Signatures.npy', array_carac)

extraction(liste_image, list_nom)
