import os
from descriteurs import glcm,glcm_rgb,concat_rgb
import numpy as np
import pandas as pd
 
dict_class={'iris-setosa':0,'iris-versicolour':1,'iris-virginica':2}
 
def extraction_sigantures(chemin_rep):
    list_carac=[]
    for root,_,files in os.walk(chemin_rep):
       for file in files:
           if file.lower().endswith(('.png','.jpg','jpeg','.bmp')):
               relative_path=os.path.relpath(os.path.join(root,file),chemin_rep)
               path=os.path.join(root,file)
               
               cara=concat_rgb(path) #basado en la funcion
               
               print(cara)
               class_name=os.path.dirname(relative_path)
               #cara=cara+[class_name,relative_path]
               cara=cara+[dict_class[class_name]]#usando diccionario
               list_carac.append(cara)
    signatures=np.array(list_carac)
    #np.save('Signatures_glcm.npy',signatures)
    # Sauvgarder en csv
 
    dataframe=pd.DataFrame(signatures) 
    dataframe.to_csv('Signatures_concat_rgb.csv',index=False) #aca genero el archivo csv con nombre
     
if __name__=='__main__':
    extraction_sigantures('./Iris/')