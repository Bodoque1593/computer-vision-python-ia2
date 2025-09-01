from skimage.feature import graycomatrix,graycoprops # 06 descriteurs
from BiT import bio_taxo # 14 descriteurs
from mahotas.features import haralick # 13 descriteurs

import cv2
import numpy as np

# Extraction à partir des images niveau du gris de caracteristiques

def glcm(chemin):
    data=cv2.imread(chemin,0)
    co_ocuurence=graycomatrix(data,[1],[np.pi/2],symmetric=False,normed=False)
    contrast=graycoprops(co_ocuurence,'contrast')[0,0]
    homogeneity=graycoprops(co_ocuurence,'homogeneity')[0,0]
    energy=graycoprops(co_ocuurence,'energy')[0,0]
    dissimilarity=graycoprops(co_ocuurence,'dissimilarity')[0,0]
    correlation=graycoprops(co_ocuurence,'correlation')[0,0]
    ASM=graycoprops(co_ocuurence,'ASM')[0,0]
    features=[contrast,homogeneity,energy,dissimilarity,correlation,ASM]
    features=[float(x) for x in features ]
    return features 

def haralick_feat(chemin):
    data=cv2.imread(chemin,0)
    features=haralick(data).mean(0).tolist()
    features=[float(x) for x in features ]
    return features 

def bitdesc_feat(chemin):
    data=cv2.imread(chemin,0)
    features=bio_taxo(data)
    features=[float(x) for x in features ]
    return features 

def concat(chemin):
    return glcm(chemin)+haralick_feat(chemin)+bitdesc_feat(chemin)


# Extraction à partir des images RGB
# Extraction glcm pour le canal du bleu
def glcm_Bleu(chemin):
    data=cv2.imread(chemin)
    co_ocuurence=graycomatrix(data[0],[1],[np.pi/2],symmetric=False,normed=False)
    contrast=graycoprops(co_ocuurence,'contrast')[0,0]
    homogeneity=graycoprops(co_ocuurence,'homogeneity')[0,0]
    energy=graycoprops(co_ocuurence,'energy')[0,0]
    dissimilarity=graycoprops(co_ocuurence,'dissimilarity')[0,0]
    correlation=graycoprops(co_ocuurence,'correlation')[0,0]
    ASM=graycoprops(co_ocuurence,'ASM')[0,0]
    features=[contrast,homogeneity,energy,dissimilarity,correlation,ASM]
    features=[float(x) for x in features ]
    return features 


def glcm_rgb(chemin):
    data=cv2.imread(chemin)
    data=cv2.cvtColor(data,cv2.COLOR_BGR2RGB)
    list_cara=[]
    for i in range(3):
        canal=data[:,:,i]    
        co_ocuurence=graycomatrix(canal,[1],[np.pi/2],symmetric=False,normed=False)
        contrast=graycoprops(co_ocuurence,'contrast')[0,0]
        homogeneity=graycoprops(co_ocuurence,'homogeneity')[0,0]
        energy=graycoprops(co_ocuurence,'energy')[0,0]
        dissimilarity=graycoprops(co_ocuurence,'dissimilarity')[0,0]
        correlation=graycoprops(co_ocuurence,'correlation')[0,0]
        ASM=graycoprops(co_ocuurence,'ASM')[0,0]
        features=[contrast,homogeneity,energy,dissimilarity,correlation,ASM]
        features=[float(x) for x in features ]
        list_cara.extend(features)
    return list_cara 

def haralick_feat_rgb(chemin):
    data=cv2.imread(chemin)
    data=cv2.cvtColor(data,cv2.COLOR_BGR2RGB)
    list_cara=[]
    for i in range(3):
        canal=data[:,:,i]
        features=haralick(canal).mean(0).tolist()
        features=[float(x) for x in features ]
        list_cara.extend(features)
    return list_cara

def bitdesc_feat_rgb(chemin):
    data=cv2.imread(chemin)
    data=cv2.cvtColor(data,cv2.COLOR_BGR2RGB)
    list_cara=[]
    for i in range(3):
        canal=data[:,:,i]
        features=bio_taxo(canal)
        features=[float(x) for x in features ]
        list_cara.extend(features)
    return list_cara

def concat_rgb(chemin):
    return glcm_rgb(chemin)+haralick_feat_rgb(chemin)+bitdesc_feat_rgb(chemin)


#Un solo vector largo con todas las características juntas. Esto se usa para alimentar al modelo de clasificación.

#en el examen nos pondran a hacer otras funciones por ejemplo:
#ojo con las concatenaciones, estudiarlas
#def concat_rgb_examen(chemin):
    #return haraclick_feat_rgb(chemin)+bitdesc_feat_rgb(chemin)


    #---------------------------------------------------------------------------
    #función tipo concat o concat_rgb que combine varios descripteurs.
    #Haz una función de concatenación que use sólo Haralick y Bio_Taxo en RGB"

   
   # def concat_rgb_examen(chemin):
    #return haralick_feat_rgb(chemin) + bitdesc_feat_rgb(chemin)


    #Qué hace cada descriptor (GLCM, Haralick, Bio_Taxo)

#Cómo se usan en escala de grises y en RGB


