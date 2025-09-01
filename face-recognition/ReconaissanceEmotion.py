import cv2
import face_recognition
import numpy as np

from deepface import DeepFace

chemin='SignaturesAll.npy'
signature_nom=np.load(chemin)

sigantures=signature_nom[:,:-1].astype('float')
noms=signature_nom[:,-1]

capture=cv2.VideoCapture(0)

while True:
    reponse,image=capture.read()

    if reponse:

        image_reduite=cv2.resize(image,(0,0),None,0.25,0.25)
        image_RGB=cv2.cvtColor(image_reduite,cv2.COLOR_BGR2RGB)
        emplacement_face=face_recognition.face_locations(image_RGB)
        carac_face=face_recognition.face_encodings(image_RGB,emplacement_face)

        # Comparaison entre la capture live aux signatures
        for encode,loc in zip(carac_face,emplacement_face):
            tab=face_recognition.compare_faces(sigantures,encode)
            distance_face=face_recognition.face_distance(sigantures,encode)
            minDist=np.argmin(distance_face)
            y1,x2,y2,x1=loc
            y1,x2,y2,x1=y1*4,x2*4,y2*4,x1*4

            if tab[minDist]==True:
                cv2.rectangle(image,(x1,y1),(x2,y2),(0,255,0),3)
                nom=noms[minDist]
                cv2.putText(image,nom,(x1+5,y2+25),cv2.FONT_HERSHEY_COMPLEX,1,(0,255,0),3)
            else:
                cv2.rectangle(image,(x1,y1),(x2,y2),(255,0,0),3)
                nom='Inconnu'
                cv2.putText(image,nom,(x1+5,y2+25),cv2.FONT_HERSHEY_COMPLEX,1,(0,255,0),3)


        # Detection des emotions
        try:
            fac_image=image[y1:y2,x1:x2]
            anaylse=DeepFace.analyze(fac_image,actions=['emotion'],enforce_detection=True)

            if isinstance(anaylse,list):
                anaylse=anaylse[0]
            
            emotion=anaylse.get('dominant_emotion','Rien')
            cv2.putText(image,emotion,(x1+5,y1-25),cv2.FONT_HERSHEY_COMPLEX,1,(0,255,0),3)

        
        except:
            print('erreur')


        cv2.imshow('Capture', image)
        
        if cv2.waitKey(1)==ord('q'):
            break

    else:
        break

