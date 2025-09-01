import cv2
import pygame

pygame.init()
pygame.mixer.init()
fichier=pygame.mixer.Sound('images/images/alert.wav')

capture=cv2.VideoCapture(0)

while True:
    reponse,image1=capture.read()
    reponse,image2=capture.read()

    if reponse:

        diff=cv2.absdiff(image1,image2)
        imgNG=cv2.cvtColor(diff,cv2.COLOR_BGR2GRAY)
        imgFiltre=cv2.GaussianBlur(imgNG,(5,5),0)
        
        #_,image_binaire_otsu=cv2.threshold(imgFiltre,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)

        _,image_binaire=cv2.threshold(imgFiltre,80,255,cv2.THRESH_BINARY)
        imgDilate=cv2.dilate(image_binaire,None,iterations=3)

        contoures,_=cv2.findContours(imgDilate,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)

        seuil=1000
        for con in contoures:
            if cv2.contourArea(con)<seuil:
                continue
            fichier.play()
            x,y,largeur,hauteur=cv2.boundingRect(con)
            cv2.rectangle(image1,(x,y),(x+largeur,y+hauteur),(0,0,255),3)
                
        cv2.imshow('Capture', image1)
        
        if cv2.waitKey(1)==ord('q'):
            break

    else:
        break



